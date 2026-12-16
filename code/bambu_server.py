"""Bambu batched GPU server core (14/12/2026).
fp16 autocast + ConvSTFT (fp16-safe STFT) + length buckets + torch.compile (dynamic shapes).
RTX 3060 12 GB, padded batches (bucket > 1): ~144 concurrent real-time streams; eager without compile: ~80.
Usage:
    tts = BambuServer("weights/bambu.pth", "config.yml", "voices")
    wavs = tts.speak(["Xin chào.", "Hôm nay trời đẹp."], ["vi_nu1_bac", "vi_nam1_bac"])   # 24 kHz float32 numpy
"""
import os, sys, json
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parent.parent
ST2 = ROOT / "code" / "may_kokoro" / "st2"
sys.path[:0] = [str(ST2), str(ROOT / "code" / "src"), str(ROOT / "code"), str(ROOT / "code" / "stubs")]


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
    def __init__(self, ckpt, config, voices_dir, compile=True, device="cuda"):
        import yaml
        ckpt, config, voices_dir = (str(Path(p).resolve()) for p in (ckpt, config, voices_dir))
        cwd = os.getcwd(); os.chdir(ST2)
        from models import build_model, load_ASR_models, load_F0_models, load_checkpoint
        from Utils.PLBERT.util import load_plbert
        from utils import recursive_munch
        from Modules.diffusion.sampler import DiffusionSampler, ADPM2Sampler, KarrasSchedule
        cfg = yaml.safe_load(open(config))
        self.has_diffusion = not ckpt.endswith(".safetensors")
        if self.has_diffusion:
            m = build_model(recursive_munch(cfg["model_params"]), load_ASR_models(cfg["ASR_path"], cfg["ASR_config"]),
                            load_F0_models(cfg["F0_path"]), load_plbert(cfg["PLBERT_dir"]))
            m, _, _, _ = load_checkpoint(m, None, ckpt)
        else:                                     # bambu-breeze-v1-fp16.safetensors: the five inference blocks only, no other file needed
            from safetensors.torch import load_file
            m = build_model(recursive_munch(cfg["model_params"]), None, None, load_plbert(cfg["PLBERT_dir"])); W = load_file(ckpt)
            for k in ("bert", "bert_encoder", "predictor", "decoder", "text_encoder"):
                m[k].load_state_dict({n[len(k) + 1:]: v for n, v in W.items() if n.startswith(k + ".")}, strict=True)
        os.chdir(cwd)
        for k in ["text_aligner", "pitch_extractor", "mpd", "msd", "wd", "style_encoder", "predictor_encoder"]: m.pop(k, None)
        for k in m:
            m[k].eval().to(device)
            for p in m[k].parameters(): p.requires_grad_(False)
        for mod in m.decoder.modules():
            if hasattr(mod, "stft") and mod.stft.__class__.__name__ == "TorchSTFT": mod.stft = ConvSTFT(mod.stft).to(device)
            if isinstance(getattr(mod, "upsample_scale", None), np.generic): mod.upsample_scale = mod.upsample_scale.item()
            if isinstance(mod, torch.nn.Upsample) and isinstance(mod.scale_factor, np.generic): mod.scale_factor = float(mod.scale_factor)
        if compile and device.startswith("cuda") and torch.cuda.get_device_capability()[0] < 7:
            compile = False                       # triton (torch.compile backend) needs compute capability >= 7.0
        if compile:
            import torch._dynamo as dyn
            dyn.config.cache_size_limit = 64
            for k in ("decoder", "text_encoder", "bert"): m[k] = torch.compile(m[k], dynamic=True)
            m.predictor.F0Ntrain = torch.compile(m.predictor.F0Ntrain, dynamic=True)
        self.m, self.dev = m, device
        self.smp = DiffusionSampler(m.diffusion.diffusion, sampler=ADPM2Sampler(), sigma_schedule=KarrasSchedule(sigma_min=0.0001, sigma_max=3.0, rho=9.0), clamp=False)
        self.voices = {p.stem: torch.from_numpy(np.load(p)).to(device) for p in Path(voices_dir).glob("*.npy")}

    def speak(self, texts, voices, lang="vi", bucket=1, diffusion=False):
        """One sentence at a time by default. bucket > 1 pads sentences into one GPU batch: much higher throughput, but the
        padding currently adds false pauses to the shorter sentences, so keep bucket=1 when quality matters.
        Each voice reads with its own fixed style vector, as Kokoro does; diffusion=True samples a new style per sentence
        instead, which reads faster and drops pauses."""
        if diffusion and not self.has_diffusion: raise ValueError("the fp16 file has no style diffusion block: use weights/bambu.pth for diffusion=True")
        from may_kokoro.tokens import encode_ids
        from bambu_batch import synth_batch
        enc = espeak_ids if lang in ESPEAK_LANGS else encode_ids
        ids = [enc(t, lang) for t in texts]; R = torch.stack([self.voices[v] for v in voices])
        order = sorted(range(len(ids)), key=lambda k: len(ids[k])); out = [None] * len(ids)
        for i in range(0, len(order), bucket):
            g = order[i:i + bucket]
            for k, y in zip(g, synth_batch(self.m, self.smp, [ids[k] for k in g], R[g], diffusion=diffusion, fp16=True)): out[k] = y.numpy()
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
