"""Shared pieces for the tone ear and the stage-2 tone / pitch-range losses.
Contour features are computed the same way on numpy (ear data, evaluation) and in torch (training loss, differentiable
in the F0 values)."""
import numpy as np
import torch

# Bambu vi tone rows (tokens.py: T1..T8): ngang, huyen, sac, hoi, nga, nang, sac-checked, nang-checked
TONE_ROW = {144: 0, 145: 1, 146: 2, 149: 3, 150: 4, 151: 5, 152: 6, 153: 7}
TONE_NAMES = ['ngang', 'huyen', 'sac', 'hoi', 'nga', 'nang', 'sac_c', 'nang_c']
NPT = 12          # contour points
SPACE = 16        # word separator id
MIN_VOICED = 3


def syllable_groups(ids):
    """token index groups separated by the space id (one Vietnamese syllable per group)."""
    groups, cur = [], []
    for k, t in enumerate(ids):
        if t == SPACE:
            if cur: groups.append(cur); cur = []
        else: cur.append(k)
    if cur: groups.append(cur)
    return groups


def mas(a):
    """monotonic alignment search on (T_tok, T_frm) log-probs -> frames per token (>=1 each)."""
    T, F = a.shape
    if F < T: return None
    Q = np.full((T, F), -1e9); Q[0, 0] = a[0, 0]
    for j in range(1, F):
        Q[:, j] = np.maximum(Q[:, j - 1], np.concatenate([[-1e9], Q[:-1, j - 1]])) + a[:, j]
    d = np.zeros(T, int); i = T - 1
    for j in range(F - 1, -1, -1):
        d[i] += 1
        if i > 0 and j > 0 and Q[i - 1, j - 1] >= Q[i, j - 1]: i -= 1
    return d


def contour_feats(f0, voiced, ref_logf0):
    """numpy: 12-pt semitone contour over voiced frames + log duration + voiced fraction."""
    idx = np.where(voiced)[0]
    if len(idx) < MIN_VOICED: return None
    st = 12 * (np.log(f0[idx]) - ref_logf0) / np.log(2)
    pos = np.linspace(0, len(idx) - 1, NPT)
    c = np.interp(pos, np.arange(len(idx)), st)
    return np.concatenate([c, [np.log(len(voiced)), len(idx) / len(voiced)]]).astype(np.float32)


def contour_feats_torch(f0, idx, n_frames, ref_logf0):
    """torch version; f0: 1-D tensor (grad), idx: LongTensor of voiced frame indices inside the syllable."""
    st = 12 * (torch.log(f0[idx].clamp(min=30.0)) - ref_logf0) / np.log(2)
    L = len(idx)
    pos = torch.linspace(0, L - 1, NPT, device=f0.device)
    lo = pos.floor().long().clamp(max=L - 1); hi = (lo + 1).clamp(max=L - 1); w = pos - lo.float()
    c = st[lo] * (1 - w) + st[hi] * w
    extra = torch.tensor([np.log(n_frames), L / n_frames], device=f0.device, dtype=c.dtype)
    return torch.cat([c, extra])


class Ear(torch.nn.Module):
    def __init__(self, n_in=NPT + 2, h=96, n_out=8):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(n_in, h), torch.nn.GELU(), torch.nn.Linear(h, h), torch.nn.GELU(),
                                       torch.nn.Linear(h, n_out))
        self.register_buffer('mu', torch.zeros(n_in)); self.register_buffer('sd', torch.ones(n_in))

    def forward(self, x):
        return self.net((x - self.mu) / self.sd)


HOI, NGA = 3, 4


def batch_tone_and_range(F0_fake, F0_real, texts, input_lengths, d_gt, starts, mel_len, ear, dialects=None):
    """Tone CE of the ear on the predictor's F0 + one-sided pitch-range loss, on each item's training crop.
    F0_* : (B, 2*mel_len) at mel-frame rate; d_gt: (B, T_text) frames/2 per token; starts: crop start (frames/2).
    Voiced frames are taken from the recording (F0_real > 30) for both, so the shapes are compared on the same frames.
    dialects (per item): 'Bac' -> all 8 tone classes; 'Nam' / '?' -> hoi and nga count as one (nat2's 5-class rule);
    'Trung' -> no tone loss (the ear, trained on viVoice, does not know Central tones); the range loss applies to all."""
    logits, labels, merge, rng = [], [], [], []
    for b in range(F0_fake.shape[0]):
        ids = texts[b, :int(input_lengths[b])].tolist()
        voiced = F0_real[b] > 30
        if voiced.sum() < 20: continue
        vidx = torch.where(voiced)[0]
        ref = torch.log(F0_fake[b, vidx].clamp(min=30.0)).mean()
        # one-sided range: predicted std (semitones, voiced) should not fall below the recording's
        st_f = 12 * torch.log(F0_fake[b, vidx].clamp(min=30.0)) / np.log(2)
        st_r = 12 * torch.log(F0_real[b, vidx]) / np.log(2)
        rng.append(torch.relu(st_r.std() - st_f.std()))
        # texts carry a 0 pad at both ends; the aligner rows were sliced [1:], so d_gt[j] belongs to texts[j+1]
        dia = (dialects[b] if dialects is not None else 'Bac') or '?'
        if dia == 'Trung': continue
        cum = torch.cat([torch.zeros(1, device=d_gt.device), torch.cumsum(d_gt[b, :len(ids) - 1], 0)])
        s0 = int(starts[b]) * 2; s1 = s0 + 2 * mel_len
        for g in syllable_groups(ids[1:-1]):
            gg = [k + 1 for k in g]                       # text indices
            lab = next((TONE_ROW[ids[k]] for k in gg if ids[k] in TONE_ROW), None)
            if lab is None: continue
            a = int(cum[gg[0] - 1].item()) * 2; e = int(cum[gg[-1]].item()) * 2
            if a < s0 or e > s1 or e <= a: continue
            seg = torch.arange(a - s0, e - s0, device=F0_fake.device)
            vi = seg[voiced[seg]]
            if len(vi) < MIN_VOICED: continue
            logits.append(ear(contour_feats_torch(F0_fake[b], vi, e - a, ref).unsqueeze(0)))
            labels.append(lab); merge.append(dia != 'Bac' and lab in (HOI, NGA))
    z = F0_fake.sum() * 0
    if labels:
        lp = torch.log_softmax(torch.cat(logits), -1)
        allow = torch.nn.functional.one_hot(torch.tensor(labels, device=lp.device), lp.shape[-1]).bool()
        mg = torch.tensor(merge, device=lp.device)
        allow[mg, HOI] = True; allow[mg, NGA] = True
        loss_tone = -torch.logsumexp(lp.masked_fill(~allow, -1e9), -1).mean()
    else:
        loss_tone = z
    loss_range = torch.stack(rng).mean() if rng else z
    return loss_tone, loss_range, len(labels)
