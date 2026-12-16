"""Audio side of Bambu, numpy only: shared by the PyTorch and the ONNX code."""
import numpy as np

PAUSES = {0, 1, 2, 3, 4, 5, 6, *range(9, 17)}             # sentence boundary, punctuation and space in Kokoro's vocabulary


def clean_edges(y, frames, ids, hop, sr=24000):
    """Some voices add a short stray sound in the silence before the first word or after the last one. The predicted length of
    every token says where the words are, so what sounds outside them is set to zero. The length stays.
    y: waveform; frames: frames per token [len(ids) + 2]; hop: samples per frame."""
    y = np.array(y, np.float32).reshape(-1); full = [0, *ids, 0]
    said = [k for k, t in enumerate(full) if t not in PAUSES]; h = sr // 200; n = len(y) // h          # 5 ms steps
    if not said or n < 20: return y
    ends = np.cumsum(np.asarray(frames)) * hop; first, last = int(ends[said[0] - 1]) // h, int(ends[said[-1]]) // h
    e = 10 * np.log10((y[:n * h].reshape(n, h) ** 2).mean(1) + 1e-10); quiet = e < np.percentile(e, 95) - 30; need = 10   # 50 ms
    fade = np.linspace(1, 0, 2 * h, dtype=np.float32)
    for a in range(last, n - need + 1):                   # first silence after the last word
        if quiet[a:a + need].all(): c = (a + 4) * h; y[c:c + 2 * h] *= fade; y[c + 2 * h:] = 0; break
    a, b = max(first - 32, 0), min(first, n)              # the quietest point in the 160 ms before the first word
    if b - a > 8:
        c = (a + 2 + int(np.argmin(np.convolve(e[a:b], np.ones(4) / 4, "valid")))) * h; k = min(2 * h, c)
        y[c - k:c] *= fade[::-1][2 * h - k:]; y[:c - k] = 0
    return y
