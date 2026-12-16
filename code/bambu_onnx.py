# Bambu ONNX runtime (reference, numpy + onnxruntime): text ids -> PL-BERT -> diffusion style (ADPM2, 5 steps) -> synth.
import numpy as np, onnxruntime as ort
from math import sqrt

from audio_tools import clean_edges

class Bambu:
    def __init__(self, d, threads=None, suffix=""):
        so = ort.SessionOptions()
        if threads: so.intra_op_num_threads = threads
        P = ["CPUExecutionProvider"]
        self.bert = ort.InferenceSession(f"{d}/bambu_bert{suffix}.onnx", so, providers=P)
        self.den, self._den = None, lambda: ort.InferenceSession(f"{d}/bambu_denoise{suffix}.onnx", so, providers=P)   # only for diffusion=True
        self.syn = ort.InferenceSession(f"{d}/bambu_synth{suffix}.onnx", so, providers=P)
        self.dt = np.float32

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

    def __call__(self, ids, ref_s, diffusion=False, speed=1.0, seed=0):
        x = np.array([[0, *ids, 0]], np.int64)
        bd = self.bert.run(None, {"input_ids": x})[0]
        rs = ref_s.reshape(1, 256).astype(self.dt)
        s = self.style(bd, rs, np.random.default_rng(seed)).astype(self.dt) if diffusion else rs
        y, *frames = self.syn.run(None, {"input_ids": x, "bd": bd, "style": s, "speed": np.array([speed], self.dt)})
        y = y.astype(np.float32).reshape(-1)
        if not frames: return y                           # ONNX file from before 17 Dec 2026: no token lengths
        f = frames[0].reshape(-1)[:x.shape[1]]; return clean_edges(y, f, ids, int(round(len(y) / f.sum())))
