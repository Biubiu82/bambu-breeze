# Bambu on a CPU, numpy + onnxruntime: text -> PL-BERT -> the synth file of the voice -> 24 kHz audio. No PyTorch.
import json, threading
from math import sqrt
from pathlib import Path

import numpy as np, onnxruntime as ort

from audio_tools import clean_edges

FILES = {"v1": "bambu_synth", "vi12": "bambu_synth_vi", "en12": "bambu_synth_en"}      # voices.json says which one a voice needs


class Bambu:
    def __init__(self, d, threads=None, suffix="", voices=None):
        """d: the folder with the .onnx files. voices: the folder with the voices (next to d unless given)."""
        so = ort.SessionOptions()
        if threads: so.intra_op_num_threads = threads
        P = ["CPUExecutionProvider"]
        self.bert = ort.InferenceSession(f"{d}/bambu_bert{suffix}.onnx", so, providers=P)
        self.den, self._den = None, lambda: ort.InferenceSession(f"{d}/bambu_denoise{suffix}.onnx", so, providers=P)   # only for diffusion=True
        self._syn, self._load = {}, lambda p: ort.InferenceSession(f"{d}/{FILES[p]}{suffix}.onnx", so, providers=P)      # each one loaded at its first use
        self.dt, self.lock = np.float32, threading.Lock()
        v = Path(voices or Path(d).absolute().parent / "voices"); self.voices = {}
        if (v / "voices.json").exists():
            for i in json.load(open(v / "voices.json", encoding="utf8")):
                n = i.get("new") or i; q = n.get("pack", "v1")
                if not Path(f"{d}/{FILES[q]}{suffix}.onnx").exists(): n, q = i, i.get("pack", "v1")
                if Path(f"{d}/{FILES[q]}{suffix}.onnx").exists() and (v / f"{n['id']}.npy").exists():
                    self.voices[i["id"]] = (q, np.load(v / f"{n['id']}.npy"), i.get("lang", "vi"))

    def syn(self, pack):
        with self.lock:
            if pack not in self._syn: self._syn[pack] = self._load(pack)
            return self._syn[pack]

    def speak(self, text, voice, lang=None, speed=1.0):
        """Text of any length -> float32 audio, 24 kHz. lang: the language of the voice unless given."""
        from text_tools import encode, split_sentences
        q, _, own = self.voices[voice]; lang = lang or own
        if own == "en" and lang != "en": raise ValueError(f"{voice} is an English voice: it reads lang='en' only")
        ids = [encode(s, lang) for s in split_sentences(text, lang)]
        return np.concatenate([self.read(i, voice, speed) for i in ids if i])

    def read(self, ids, voice, speed=1.0):
        """Token ids of one sentence -> float32 audio"""
        q, ref, _ = self.voices[voice]; y = self(ids, ref, speed=speed, pack=q); p = float(np.abs(y).max())
        return y * (.98 / p) if p > .98 else y

    @staticmethod
    def sigmas(n=5, smin=1e-4, smax=3.0, rho=9.0):
        st = np.arange(n) / (n - 1)
        s = (smax ** (1 / rho) + st * (smin ** (1 / rho) - smax ** (1 / rho))) ** rho
        return np.concatenate([s, [0.0]])

    def style(self, bd, ref_s, rng, steps=5):
        self.den = self.den or self._den()
        f = lambda x, sg: self.den.run(None, {"x": x.astype(self.dt), "sigma": np.array([sg], self.dt), "bd": bd, "features": ref_s})[0].astype(np.float32)
        S = self.sigmas(steps); x = S[0] * rng.standard_normal((1, 1, 256)).astype(np.float32)
        for i in range(steps - 1):
            sg, sn = S[i], S[i + 1]
            up = sqrt(sn ** 2 * (sg ** 2 - sn ** 2) / sg ** 2); down = sqrt(sn ** 2 - up ** 2); mid = (sg + down) / 2
            d = (x - f(x, sg)) / sg; xm = x + d * (mid - sg)
            dm = (xm - f(xm, mid)) / mid; x = x + dm * (down - sg)
            x = x + rng.standard_normal(x.shape).astype(np.float32) * up
        return x[:, 0]

    def __call__(self, ids, ref_s, diffusion=False, speed=1.0, seed=0, pack="v1"):
        x = np.array([[0, *ids, 0]], np.int64)
        bd = self.bert.run(None, {"input_ids": x})[0]
        rs = ref_s.reshape(1, 256).astype(self.dt)
        s = self.style(bd, rs, np.random.default_rng(seed)).astype(self.dt) if diffusion else rs
        y, *frames = self.syn(pack).run(None, {"input_ids": x, "bd": bd, "style": s, "speed": np.array([speed], self.dt)})
        y = y.astype(np.float32).reshape(-1)
        if not frames: return y                           # ONNX file from before 17 Dec 2026: no token lengths
        f = frames[0].reshape(-1)[:x.shape[1]]; return clean_edges(y, f, ids, int(round(len(y) / f.sum())))
