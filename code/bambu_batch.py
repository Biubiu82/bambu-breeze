# Batched Bambu inference: several sentences in one GPU pass, each one computed as if it were alone.
# A batch pads the short sentences to the longest one. Three places used to mix that padding into the speech and are fixed here:
#   1. the duration LSTM and the F0/energy LSTM run on packed sequences, so the backward pass starts at the real last step;
#   2. AdaIN takes its mean and variance over the real frames only;
#   3. frames after the end are zeroed before every upsampling / output convolution, as at the edge of a single sentence.
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence as pack, pad_packed_sequence as unpack


class _Ctx:
    fr = None                                     # real frames per item, [B]; None while calibrating
    F = None


C = _Ctx()


def _mask(x, k, r):
    n = C.fr * k + r
    return (torch.arange(x.shape[-1], device=x.device)[None, :] < n[:, None])[:, None], n[:, None, None]


class MaskedAdaIN(nn.Module):
    """AdaIN1d over the real frames; k, r: this layer runs at frames * k + r time steps."""
    def __init__(self, old):
        super().__init__(); self.fc, self.norm, self.k, self.r = old.fc, old.norm, 0, 0

    def forward(self, x, s):
        gamma, beta = torch.chunk(self.fc(s).unsqueeze(-1), 2, dim=1)
        if C.fr is None:
            self.k, self.r = x.shape[-1] // C.F, x.shape[-1] % C.F
            return (1 + gamma) * self.norm(x) + beta
        m, n = _mask(x, self.k, self.r); x = x * m
        with torch.autocast("cuda", enabled=False):                # statistics in fp32, the signal itself stays in fp16
            mu = x.sum(-1, keepdim=True, dtype=torch.float32) / n
            var = torch.linalg.vector_norm(x, dim=-1, keepdim=True, dtype=torch.float32) ** 2 / n - mu * mu
            a = (1 + gamma.float()) / torch.sqrt(var.clamp(min=0) + 1e-5)
            return x * a.to(x.dtype) + (beta.float() - mu * a).to(x.dtype) * m


class Trim(nn.Module):
    """zero everything after the end of each item, then the wrapped convolution"""
    def __init__(self, conv):
        super().__init__(); self.conv, self.k, self.r = conv, 0, 0

    def forward(self, x):
        if C.fr is None:
            self.k, self.r = x.shape[-1] // C.F, x.shape[-1] % C.F
            return self.conv(x)
        return self.conv(x * _mask(x, self.k, self.r)[0])


def _f0n(p, x, s):                                # the convolution half of ProsodyPredictor.F0Ntrain
    f = n = x
    for b in p.F0: f = b(f, s)
    for b in p.N: n = b(n, s)
    return p.F0_proj(f).squeeze(1), p.N_proj(n).squeeze(1)


class F0N(nn.Module):
    def __init__(self, p): super().__init__(); self.F0, self.N, self.F0_proj, self.N_proj = p.F0, p.N, p.F0_proj, p.N_proj
    def forward(self, x, s): return _f0n(self, x, s)


@torch.no_grad()
def make_pad_safe(m):
    """Patch the model in place (once) and learn the time scale of every layer from one dry run."""
    if getattr(m.decoder, "pad_safe", False): return m
    for root in (m.predictor, m.decoder):
        for mod in list(root.modules()):
            for n, ch in list(mod.named_children()):
                if type(ch).__name__ == "AdaIN1d": setattr(mod, n, MaskedAdaIN(ch).to(next(ch.parameters()).device).eval())
    g = m.decoder.generator
    g.ups = nn.ModuleList(Trim(c) for c in g.ups); g.noise_convs = nn.ModuleList(Trim(c) for c in g.noise_convs); g.conv_post = Trim(g.conv_post)
    m.predictor.f0n = F0N(m.predictor); dev = next(m.decoder.parameters()).device
    C.F, C.fr = 211, None; s = torch.zeros(1, 128, device=dev)
    f0, n = m.predictor.f0n(torch.randn(1, 512, C.F, device=dev), s); m.decoder(torch.randn(1, 512, C.F, device=dev), f0, n, s)
    for root in (m.predictor, m.decoder, m.text_encoder):          # same weights, without rebuilding them on every call
        for mod in root.modules():
            if hasattr(mod, "weight_g"): nn.utils.remove_weight_norm(mod)
    m.decoder.pad_safe = True
    return m


def compile_blocks(m):
    """torch.compile the heavy blocks. Compiled code is used for batches of FAST sentences or more (about 2x faster); smaller
    batches keep the plain blocks, because torch.compile would recompile for their shapes. First use takes 3 to 5 minutes."""
    import os, shutil, warnings
    import torch._dynamo as dyn
    make_pad_safe(m)
    if not (os.environ.get("CC") or any(shutil.which(c) for c in ("gcc", "cc", "clang", "cl"))):
        warnings.warn("Bambu: no C compiler found, running without torch.compile (about half the batch speed). On Linux: apt install build-essential"); return
    dyn.config.cache_size_limit = 64
    m.fast = dict(decoder=torch.compile(m.decoder, dynamic=True), f0n=torch.compile(m.predictor.f0n, dynamic=True), bert=torch.compile(m.bert, dynamic=True))


FAST = 8


def _lstm(net, x, L, total):
    if int(L.min()) == total: return net(x)[0]
    net.flatten_parameters()
    return unpack(net(pack(x, L.cpu(), batch_first=True, enforce_sorted=False))[0], batch_first=True, total_length=total)[0]


def length_to_mask(L):
    return torch.arange(int(L.max()), device=L.device)[None, :] >= L[:, None]       # True = padding


@torch.no_grad()
def synth_batch(m, smp, ids_list, refs, diffusion=False, fp16=False, steps=5, speed=1.0, return_dur=False, parts=None):
    """-> list of 24 kHz waveforms; with return_dur, list of (wave, frames per token [len(ids)+2], samples per frame).
    speed > 1 reads faster (durations / speed, as Kokoro's speed)."""
    make_pad_safe(m); dev = refs.device; n_real = len(ids_list); fast = m.get("fast")
    if fast and 4 <= n_real < FAST:                                                       # fill up with copies of the shortest sentence
        k = min(range(n_real), key=lambda q: len(ids_list[q])); extra = FAST - n_real
        ids_list = list(ids_list) + [ids_list[k]] * extra; refs = torch.cat([refs, refs[k:k + 1].expand(extra, -1)])
    B = len(ids_list); fast = fast if fast and B >= FAST else dict(decoder=m.decoder, f0n=m.predictor.f0n, bert=m.bert)
    L = torch.tensor([len(i) + 2 for i in ids_list], device=dev); T = int(L.max())
    x = torch.zeros(B, T, dtype=torch.long, device=dev)
    for b, ids in enumerate(ids_list): x[b, 1:len(ids) + 1] = torch.tensor(ids, device=dev)
    tm = length_to_mask(L)
    with torch.autocast("cuda", dtype=torch.float16, enabled=fp16 and dev.type == "cuda"):
        bd = fast["bert"](x, attention_mask=(~tm).int())
        d_en = m.bert_encoder(bd).transpose(-1, -2)
        rs = refs
        if diffusion:
            rs = smp(noise=torch.randn((B, 1, 256), device=dev), embedding=bd, embedding_scale=1, features=refs, num_steps=steps).squeeze(1)
        s = rs[:, 128:]
        d = m.predictor.text_encoder(d_en, s, L, tm)
        dur = torch.sigmoid(m.predictor.duration_proj(_lstm(m.predictor.lstm, d, L, T))).sum(-1) / speed      # [B,T]
        pd = torch.round(dur).clamp(min=1).long().masked_fill(tm, 0)
        fr = pd.sum(1); Fm = int(fr.max())
        cum = torch.cumsum(pd, 1)                                                         # frame j belongs to token k if cum[k-1] <= j < cum[k]
        j = torch.arange(Fm, device=dev)[None, None, :]
        aln = ((j >= (cum - pd)[:, :, None]) & (j < cum[:, :, None])).float()             # [B,T,F]
        C.fr = fr
        h = _lstm(m.predictor.shared, (d.transpose(-1, -2) @ aln).transpose(-1, -2), fr, Fm).transpose(-1, -2)
        F0, N = fast["f0n"](h, s)
        keep = torch.arange(2 * Fm, device=dev)[None, :] < 2 * fr[:, None]
        F0, N = F0 * keep, N * keep
        y = fast["decoder"](m.text_encoder(x, L, tm) @ aln, F0, N, rs[:, :128])
    if parts is not None: parts += [dict(pd=pd[b, :int(L[b])].cpu(), F0=F0[b, :2 * int(fr[b])].float().cpu(), N=N[b, :2 * int(fr[b])].float().cpu()) for b in range(n_real)]
    y = y.reshape(B, -1).float()
    hop = y.shape[1] // Fm
    if return_dur:
        return [(y[b, : int(fr[b]) * hop].cpu(), pd[b, : int(L[b])].cpu(), hop) for b in range(n_real)]
    return [y[b, : int(fr[b]) * hop].cpu() for b in range(n_real)]
