"""Bambu batched GPU server core.
fp16 autocast + ConvSTFT (fp16-safe STFT) + padding-safe batches + torch.compile after warm_up().
RTX 3060 12 GB: 128 real-time streams, 4.6 GB VRAM (after warm_up, torch 2.8); 64 without it.
Usage:
    tts = BambuServer("weights/bambu.pth", "config.yml", "voices")
    wavs = tts.speak(["Xin chào.", "Hôm nay trời đẹp."], ["vi_nu1_bac", "vi_nam1_bac"])   # 24 kHz float32 numpy
"""
import heapq, itertools, json, os, sys, threading, time
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parent.parent
ST2 = ROOT / "code" / "may_kokoro" / "st2"
sys.path[:0] = [str(ST2), str(ROOT / "code" / "src"), str(ROOT / "code"), str(ROOT / "code" / "stubs")]


from text_tools import short_years

SR, SPACE_ID = 24000, 16                          # 16 = " " in Kokoro's vocabulary
# Files of the newer voices, looked for next to the v1 weights. voices.json says which one a voice needs ("pack"); without the file the voice is left out.
PACKS = {"vi12": "bambu-breeze-vi.safetensors", "en12": "bambu-breeze-en.safetensors"}

TAIL = {"v1": 6, "vi12": 8, "en12": 8}                   # see synth_batch


class WithTable(torch.nn.Module):
    """Text encoder of the English voices."""
    def __init__(self, enc, table): super().__init__(); self.enc = enc; self.register_buffer("table", table.float())
    def forward(self, x, lengths, mask): y = self.enc(x, lengths, mask); return y + self.table[x].transpose(-1, -2).to(y.dtype)


def fit(y):
    """Lower a whole sentence that would go over full scale, instead of cutting its peaks off (that crackles)."""
    p = float(np.abs(y).max()) if len(y) else 0.
    return y * (.98 / p) if p > .98 else y


@dataclass
class Word:
    text: str                                     # as spoken: "1,5%" comes out as "một phẩy năm phần trăm"
    start: float                                  # seconds from the start of this sentence
    end: float


@dataclass
class Result:
    text: str
    audio: np.ndarray                             # float32, 24 kHz
    words: list = field(default_factory=list)     # predicted word times
    offset: float = 0.0                           # where this sentence starts in the whole reading


def encode_text(text, lang="vi"):
    """-> (token ids, word index of each id, words)"""
    if lang in ESPEAK_LANGS: ids = espeak_ids(text, lang); return ids, [0] * len(ids), [text]
    from may_kokoro.tokens import encode_ids_words
    ids, wof, words = encode_ids_words(short_years(text) if lang == "vi" else text, lang)
    return ids, wof, words


def result(text, enc, out, offset=0.0):
    ids, wof, words = enc; y, pd, hop = out; ends = np.cumsum(np.asarray(pd)) * hop / SR; spans = {}
    for k, w in enumerate(wof):               # ids[k] is token k + 1: the sentence boundary comes first
        if ids[k] == SPACE_ID: continue       # the pause after a word is not part of it
        a, b = float(ends[k]), float(ends[k + 1]); lo, hi = spans.get(w, (a, b)); spans[w] = (min(lo, a), max(hi, b))
    ws = [Word(words[w], round(a, 3), round(b, 3)) for w, (a, b) in sorted(spans.items()) if any(c.isalnum() for c in words[w])]
    return Result(text, np.asarray(y), ws, round(offset, 3))


class Batcher:
    """Many callers, one GPU: every pass takes the most urgent sentences that are waiting and reads them together."""
    def __init__(self, server, max_batch=12):
        self.s, self.max_batch, self.heap, self.n, self.cv = server, max_batch, [], itertools.count(), threading.Condition()
        threading.Thread(target=self._loop, daemon=True).start()

    def submit(self, ids, voice, speed=1.0, due=None):
        """due: time.monotonic() at which the sentence is needed. -> Future of (audio, frames per token, samples per frame)"""
        f = Future()
        with self.cv: heapq.heappush(self.heap, (due or time.monotonic() + .3, next(self.n), ids, voice, speed, f)); self.cv.notify()
        return f

    def _loop(self):
        while True:
            with self.cv:
                while not self.heap: self.cv.wait()
                g = [heapq.heappop(self.heap) for _ in range(min(self.max_batch, len(self.heap)))]
            g = [x for x in g if x[5].set_running_or_notify_cancel()]
            if not g: continue
            packs = {}
            for x in g: packs.setdefault(self.s.pack[x[3]], []).append(x)      # still the most urgent sentence first
            for q, g in packs.items():
                try:
                    for x, y in zip(g, self.s.read(q, [x[2] for x in g], [x[3] for x in g], [float(x[4]) for x in g])): x[5].set_result(y)
                except Exception as e:
                    for x in g: x[5].set_exception(e)


class ConvSTFT(torch.nn.Module):
    """conv1d DFT + conv_transpose1d inverse (n_fft 20, hop 5): same maths as torch.stft/istft(center=True), fp16-safe."""
    def __init__(self, old):
        super().__init__()
        n, h = old.filter_length, old.hop_length; self.n, self.h = n, h
        w = old.window.double(); k = torch.arange(n // 2 + 1, dtype=torch.float64)[:, None]; t = torch.arange(n, dtype=torch.float64)[None]
        ang = 2 * np.pi * k * t / n
        self.register_buffer("fr", (torch.cos(ang) * w).float()[:, None, :]); self.register_buffer("fi", (-torch.sin(ang) * w).float()[:, None, :])
        c = torch.full((n // 2 + 1, 1), 2.0, dtype=torch.float64); c[0] = 1; c[-1] = 1
        self.register_buffer("ir", (torch.cos(ang) * c / n * w).float()[:, None, :]); self.register_buffer("ii", (-torch.sin(ang) * c / n * w).float()[:, None, :])
        self.register_buffer("w2", (w ** 2).float()[None, None, :])
    def transform(self, x):
        x = torch.nn.functional.pad(x[:, None], (self.n // 2, self.n // 2), mode="reflect")
        re = torch.nn.functional.conv1d(x, self.fr.to(x.dtype), stride=self.h); im = torch.nn.functional.conv1d(x, self.fi.to(x.dtype), stride=self.h)
        ph = torch.atan2(im.float(), re.float())
        # DC and Nyquist bins: imag is exactly 0 in torch.stft (training-time maths), so the angle is 0 or pi.
        # The conv basis leaves a signed zero / ~1e-16 there and atan2 flips between +pi and -pi -> metallic noise.
        edge = lambda k: torch.where(re[:, k:k + 1].float() < 0, torch.full_like(ph[:, :1], np.pi), torch.zeros_like(ph[:, :1]))
        ph = torch.cat([edge(0), ph[:, 1:-1], edge(self.n // 2)], 1)
        return torch.sqrt(re.float() ** 2 + im.float() ** 2 + 1e-14).to(x.dtype), ph.to(x.dtype)
    def inverse(self, mag, ph):
        re = mag * torch.cos(ph); im = mag * torch.sin(ph)
        y = torch.nn.functional.conv_transpose1d(re, self.ir.to(re.dtype), stride=self.h) + torch.nn.functional.conv_transpose1d(im, self.ii.to(re.dtype), stride=self.h)
        env = torch.nn.functional.conv_transpose1d(torch.ones_like(re[:, :1]).float(), self.w2, stride=self.h)
        y = y.float() / env.clamp(min=1e-11)
        return y[..., self.n // 2: -(self.n // 2)]



class BambuServer:
    def __init__(self, ckpt, config, voices_dir, compile=True, device="cuda", packs=True):
        """packs=False: only the ten v1 voices, even if the newer files are there"""
        import yaml
        ckpt, config, voices_dir = (os.path.abspath(p) for p in (ckpt, config, voices_dir))
        self.cfg, self.dev, self.lock = yaml.safe_load(open(config)), device, threading.RLock(); self.has_diffusion = not ckpt.endswith(".safetensors")
        if compile and (device == "mps" or device.startswith("cuda") and torch.cuda.get_device_capability()[0] < 7):
            compile = False                       # triton (torch.compile backend) needs compute capability >= 7.0; on a Mac compiling took over 40 GB
        self.m = self._blocks(ckpt, compile); self.ms = {"v1": self.m}
        from Modules.diffusion.sampler import DiffusionSampler, ADPM2Sampler, KarrasSchedule
        self.smp = DiffusionSampler(self.m.diffusion.diffusion, sampler=ADPM2Sampler(), sigma_schedule=KarrasSchedule(sigma_min=0.0001, sigma_max=3.0, rho=9.0), clamp=False)
        info = Path(voices_dir) / "voices.json"; info = {v["id"]: v for v in json.load(open(info, encoding="utf8"))} if info.exists() else {}
        new = {v: i["new"] for v, i in info.items() if "new" in i}; packs_of = {n["id"]: n["pack"] for n in new.values()}      # retrained voices: same id, new reading
        self.pack = {p.stem: packs_of.get(p.stem) or info.get(p.stem, {}).get("pack", "v1") for p in Path(voices_dir).glob("*.npy")}; self.lang = {v: info.get(v, {}).get("lang", "vi") for v in self.pack}
        for q, f in PACKS.items():
            f = Path(ckpt).parent / f
            if packs and f.exists() and q in self.pack.values():
                self.ms[q] = self._blocks(str(f), compile)
        self.pack = {v: q for v, q in self.pack.items() if q in self.ms}
        self.voices = {v: torch.from_numpy(np.load(Path(voices_dir) / f"{v}.npy")).to(device) for v in self.pack}
        for v, n in new.items():                  # without the new weights the first reading stays
            if n["id"] in self.voices: self.voices[v], self.pack[v] = self.voices[n["id"]], self.pack[n["id"]]

    def _build(self, asr=False):
        """empty model; StyleTTS2 finds its own files relative to its folder"""
        cwd = os.getcwd(); os.chdir(ST2); cfg = self.cfg
        try:
            from models import build_model, load_ASR_models, load_F0_models
            from Utils.PLBERT.util import load_plbert
            from utils import recursive_munch
            return build_model(recursive_munch(cfg["model_params"]), load_ASR_models(cfg["ASR_path"], cfg["ASR_config"]) if asr else None, load_F0_models(cfg["F0_path"]) if asr else None, load_plbert(cfg["PLBERT_dir"]))
        finally: os.chdir(cwd)

    def _blocks(self, ckpt, compile=False):
        if ckpt.endswith(".safetensors"):         # the five inference blocks only, no other file needed
            from safetensors.torch import load_file
            m = self._build(); W = load_file(ckpt)
            for k in ("bert", "bert_encoder", "predictor", "decoder", "text_encoder"):
                m[k].load_state_dict({n[len(k) + 1:]: v for n, v in W.items() if n.startswith(k + ".")}, strict=True)
            if "token_table" in W: m.text_encoder = WithTable(m.text_encoder, W["token_table"])
        else:
            m = self._build(asr=True); from models import load_checkpoint; m, _, _, _ = load_checkpoint(m, None, ckpt)
        for k in ["text_aligner", "pitch_extractor", "mpd", "msd", "wd", "style_encoder", "predictor_encoder"]: m.pop(k, None)
        for k in m:
            m[k].eval().to(self.dev)
            for p in m[k].parameters(): p.requires_grad_(False)
        for mod in m.decoder.modules():
            if hasattr(mod, "stft") and mod.stft.__class__.__name__ == "TorchSTFT": mod.stft = ConvSTFT(mod.stft).to(self.dev)
            if isinstance(getattr(mod, "upsample_scale", None), np.generic): mod.upsample_scale = mod.upsample_scale.item()
            if isinstance(mod, torch.nn.Upsample) and isinstance(mod.scale_factor, np.generic): mod.scale_factor = float(mod.scale_factor)
        if compile:
            from bambu_batch import compile_blocks
            compile_blocks(m)
        return m

    def read(self, pack, ids, voices, speed=1.0, return_dur=True, diffusion=False):
        """Sentences of one pack in one GPU pass -> [(audio, frames per token, samples per frame)]"""
        from bambu_batch import synth_batch
        with self.lock:                           # bambu_batch keeps the lengths of the current batch in one place
            out = synth_batch(self.ms[pack], self.smp, ids, torch.stack([self.voices[v] for v in voices]), diffusion=diffusion, fp16=True, speed=speed, return_dur=True, tail=TAIL.get(pack, 0))
        return [(fit(np.asarray(y)), d, h) for y, d, h in out]

    def warm_up(self, log=print):
        """Once, before serving: compile for common batch sizes. Takes a few minutes and about doubles the batch speed."""
        from bambu_batch import warm_up
        for q, m in self.ms.items(): warm_up(m, self.smp, torch.stack([self.voices[v] for v in self.voices if self.pack[v] == q]), log=log)

    @property
    def batcher(self):
        if not hasattr(self, "_batcher"): self._batcher = Batcher(self)
        return self._batcher

    def stream(self, text, voice, lang=None, speed=1.0):
        """Yields one Result per sentence, so playback can start after the first one. Callers in different threads share the GPU.
        lang: the language of the voice unless given."""
        from text_tools import split_sentences
        lang = self._lang(voice, lang); at, end = 0.0, None
        for piece in split_sentences(text, lang):
            enc = encode_text(piece, lang)
            if not enc[0]: continue
            res = result(piece, enc, self.batcher.submit(enc[0], voice, speed, None if end is None else end - .2).result(), at)
            d = len(res.audio) / SR; end = (end or time.monotonic()) + d; at += d
            yield res

    def _lang(self, voice, lang):
        lang = lang or self.lang[voice]
        if self.pack[voice] == "en12" and lang != "en": raise ValueError(f"{voice} is an English voice: it reads lang='en' only")
        return lang

    def speak(self, texts, voices, lang=None, bucket=48, diffusion=False):
        """Reads up to `bucket` sentences in one GPU pass, sorted by length. Every sentence comes out as if it were read alone.
        lang: the language of each voice unless given. Each voice reads with its own fixed style vector, as Kokoro does; diffusion=True
        samples a new style per sentence instead (v1 voices only), which reads faster and drops pauses."""
        if diffusion and not self.has_diffusion: raise ValueError("the fp16 file has no style diffusion block: use weights/bambu.pth for diffusion=True")
        ids = [encode_text(t, self._lang(v, lang))[0] for t, v in zip(texts, voices, strict=True)]; out = [None] * len(ids)
        for q in dict.fromkeys(self.pack[v] for v in voices):
            order = sorted((k for k in range(len(ids)) if self.pack[voices[k]] == q), key=lambda k: len(ids[k]))
            for i in range(0, len(order), bucket):
                g = order[i:i + bucket]
                for k, y in zip(g, self.read(q, [ids[k] for k in g], [voices[k] for k in g], diffusion=diffusion and q == "v1")): out[k] = y[0]
        return out


# Experimental languages (es, fr, it, pt, hi): espeak-ng IPA -> Kokoro vocab, as Kokoro/misaki do. No Bambu training
# data in these languages, so they come out with a Vietnamese accent. Needs `pip install phonemizer` + espeak-ng.
ESPEAK_LANGS = {"es": "es", "fr": "fr-fr", "it": "it", "pt": "pt-br", "hi": "hi"}
_E2M = [("a^ɪ", "I"), ("a^ʊ", "W"), ("d^ʒ", "ʤ"), ("e^ɪ", "A"), ("t^ʃ", "ʧ"), ("ɔ^ɪ", "Y"), ("ə^l", "ᵊl"), ("o^ʊ", "O"),
        ("t^s", "ʦ"), ("d^z", "ʣ"), ("ʲ", "j"), ("ɚ", "əɹ"), ("^", ""), ("ɫ", "l"), ("ʱ", "ʰ"), ("ɦ", "h")]


def espeak_ids(text, lang):
    from phonemizer.backend import EspeakBackend
    vocab = json.load(open(ROOT / "code" / "may_kokoro" / "kokoro_config.json", encoding="utf8"))["vocab"]
    ph = EspeakBackend(ESPEAK_LANGS[lang], preserve_punctuation=True, with_stress=True, tie="^",
                       language_switch="remove-flags").phonemize([text])[0]
    for a, b in _E2M: ph = ph.replace(a, b)
    return [vocab[c] for c in ph if c in vocab]
