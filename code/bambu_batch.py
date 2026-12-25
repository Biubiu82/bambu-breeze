# Batched Bambu inference: several sentences in one GPU pass, each one computed as if it were alone.
# A batch pads the short sentences to the longest one. Three places used to mix that padding into the speech and are fixed here:
#   1. the duration LSTM and the F0/energy LSTM run on packed sequences, so the backward pass starts at the real last step;
#   2. AdaIN takes its mean and variance over the real frames only;
#   3. frames after the end are zeroed before every upsampling / output convolution, as at the edge of a single sentence.
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence as pack, pad_packed_sequence as unpack

from audio_tools import clean_edges
from pauses import LIMIT, last_sounds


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


def _source(g, F0):                               # harmonic source of the generator, kept outside the compiled part
    f0 = g.f0_upsamp(F0[:, None]).transpose(1, 2)
    spec, ph = g.stft.transform(g.m_source(f0)[0].transpose(1, 2).squeeze(1))
    return torch.cat([spec, ph], dim=1)


class ResBlock(nn.Module):
    """AdaINResBlock1 with its Snake weights as plain buffers: looping over a ParameterList breaks torch.compile"""
    def __init__(self, old):
        super().__init__(); self.convs1, self.convs2, self.adain1, self.adain2 = old.convs1, old.convs2, old.adain1, old.adain2
        for i in range(len(old.convs1)): self.register_buffer(f"a{i}", old.alpha1[i].detach()); self.register_buffer(f"b{i}", old.alpha2[i].detach())

    def forward(self, x, s):
        for i in range(len(self.convs1)):
            a, b = getattr(self, f"a{i}"), getattr(self, f"b{i}")
            h = self.adain1[i](x, s); h = self.convs1[i](h + (1 / a) * (torch.sin(a * h) ** 2))
            h = self.adain2[i](h, s); x = self.convs2[i](h + (1 / b) * (torch.sin(b * h) ** 2)) + x
        return x


class Voice(nn.Module):
    """istftnet Decoder + Generator as one straight piece of code, so that torch.compile keeps it whole"""
    def __init__(self, dec): super().__init__(); self.d, self.g = dec, dec.generator

    def forward(self, asr, f0, n, s, har):
        d, g = self.d, self.g
        F0, N = d.F0_conv(f0.unsqueeze(1)), d.N_conv(n.unsqueeze(1)); res = d.asr_res(asr)
        x = d.encode(torch.cat([asr, F0, N], dim=1), s)
        for b in d.decode: x = b(torch.cat([x, res, F0, N], dim=1), s)                      # only the last block upsamples
        for i in range(g.num_upsamples):
            src = g.noise_res[i](g.noise_convs[i](har), s); x = g.ups[i](F.leaky_relu(x, 0.1))
            if i == g.num_upsamples - 1: x = F.pad(x, (1, 0), mode="reflect")
            x = x + src; k = g.num_kernels
            x = sum(g.resblocks[i * k + j](x, s) for j in range(k)) / k
        x = g.conv_post(F.leaky_relu(x)); h = g.post_n_fft // 2 + 1
        return g.stft.inverse(torch.exp(x[:, :h]), torch.sin(x[:, h:]))


@torch.no_grad()
def make_pad_safe(m):
    """Patch the model in place (once) and learn the time scale of every layer from one dry run."""
    if getattr(m.decoder, "pad_safe", False): return m
    for root in (m.predictor, m.decoder):
        for mod in list(root.modules()):
            for n, ch in list(mod.named_children()):
                if type(ch).__name__ == "AdaIN1d": setattr(mod, n, MaskedAdaIN(ch).to(next(ch.parameters()).device).eval())
    for root in (m.predictor, m.decoder):                                     # the 2x upsampling adds its bias after the end too
        for mod in root.modules():
            if type(mod).__name__ == "AdainResBlk1d" and isinstance(mod.pool, nn.ConvTranspose1d): mod.conv1 = Trim(mod.conv1)
    g = m.decoder.generator
    g.ups = nn.ModuleList(Trim(c) for c in g.ups); g.noise_convs = nn.ModuleList(Trim(c) for c in g.noise_convs); g.conv_post = Trim(g.conv_post)
    m.predictor.f0n = F0N(m.predictor); dev = next(m.decoder.parameters()).device
    g.resblocks = nn.ModuleList(ResBlock(b) for b in g.resblocks); g.noise_res = nn.ModuleList(ResBlock(b) for b in g.noise_res)
    C.F, C.fr = 211, None; s = torch.zeros(1, 128, device=dev)
    f0, n = m.predictor.f0n(torch.randn(1, 512, C.F, device=dev), s); m.voice = Voice(m.decoder); m.voice(torch.randn(1, 512, C.F, device=dev), f0, n, s, _source(g, f0))
    plain = lambda v: tuple(int(q) for q in v) if isinstance(v, tuple) else int(v)
    for root in (m.predictor, m.decoder):                          # numpy strides and paddings make torch.compile split and recompile
        for mod in root.modules():
            for k in ("stride", "padding", "kernel_size", "dilation", "output_padding", "_reversed_padding_repeated_twice"):
                v = getattr(mod, k, None)
                if isinstance(mod, (nn.Conv1d, nn.ConvTranspose1d)) and v is not None and not isinstance(v, str):
                    setattr(mod, k, [int(q) for q in v] if isinstance(v, list) else plain(v))
    for root in (m.predictor, m.decoder, m.text_encoder):          # same weights, without rebuilding them on every call
        for mod in root.modules():
            if hasattr(mod, "weight_g"): nn.utils.remove_weight_norm(mod)
    m.decoder.pad_safe = True
    return m


def compile_blocks(m):
    """Prepare torch.compile for the heavy blocks (about 2x faster). Nothing is compiled, and nothing is used, before warm_up."""
    import os, shutil, warnings
    import torch._dynamo as dyn
    make_pad_safe(m); m.fast, m.warm = None, False
    if not (os.environ.get("CC") or any(shutil.which(c) for c in ("gcc", "cc", "clang", "cl"))):
        warnings.warn("Bambu: no C compiler found, running without torch.compile (about half the batch speed). On Linux: apt install build-essential"); return
    dyn.config.cache_size_limit = 64
    m.fast = dict(voice=torch.compile(m.voice, dynamic=True), f0n=torch.compile(m.predictor.f0n, dynamic=True), bert=torch.compile(m.bert, dynamic=True))


STANCE = getattr(torch.compiler, "set_stance", None)      # torch >= 2.6
SIZES = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48)


def warm_up(m, smp, refs, sizes=SIZES, rounds=3, log=None):
    """Compile for the batch sizes a server meets. Afterwards a batch that would still need compiling runs on the plain blocks
    instead of stopping the server (torch >= 2.6; older versions use compiled code from 8 sentences up)."""
    import random, time
    if not m.get("fast"): return
    g = random.Random(0); m.warm = "compiling"; t = time.time()
    for k in range(rounds):
        for B in (sizes if STANCE else [b for b in sizes if b >= 8]):
            ids = [[g.randrange(43, 160) for _ in range(g.randint(12, 60) if k % 2 else g.randint(40, 170))] for _ in range(B)]
            synth_batch(m, smp, ids, refs[[b % len(refs) for b in range(B)]], fp16=True)
        if log: log(f"warm-up round {k + 1}/{rounds}, {time.time() - t:.0f} s")
    m.warm = True; dev = refs.device                                 # then meet every usual shape once: a new one costs the GPU about 0.1 s
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
        for B in range(1, 13):
            run = _pick(m, B); s = torch.zeros(B, 128, device=dev)
            for Fm in range(80, 361, _step(B)):
                C.fr = torch.full((B,), Fm, device=dev); f0, n = run("f0n", torch.randn(B, 512, Fm, device=dev), s)
                run("voice", torch.randn(B, 512, Fm, device=dev), f0, n, s, _source(m.decoder.generator, f0))
    if log: log(f"warm-up done, {time.time() - t:.0f} s")


def _pick(m, n):
    """the function that runs a block: compiled if it is ready for this batch, plain otherwise"""
    plain = dict(voice=m.voice, f0n=m.predictor.f0n, bert=m.bert); fast = m.get("fast")
    if not fast or not m.warm or (not STANCE and n < 4): return lambda k, *a, **kw: plain[k](*a, **kw)
    if m.warm == "compiling" or not STANCE: return lambda k, *a, **kw: fast[k](*a, **kw)

    def run(k, *a, **kw):
        with STANCE("eager_on_recompile"): return fast[k](*a, **kw)
    return run


def _lstm(net, x, L, total):
    if int(L.min()) == total: return net(x)[0]
    net.flatten_parameters()
    return unpack(net(pack(x, L.cpu(), batch_first=True, enforce_sorted=False))[0], batch_first=True, total_length=total)[0]


def _up(n, k): return -(-n // k) * k


def _step(B):
    """Round the length of a batch up, so that the GPU meets few different shapes: a new one costs it about 0.1 s, which matters for
    small batches; for large ones the extra frames would cost more."""
    return 40 if B < 8 else 16 if B < 16 else 8


def length_to_mask(L):
    return torch.arange(int(L.max()), device=L.device)[None, :] >= L[:, None]       # True = padding


@torch.no_grad()
def synth_batch(m, smp, ids_list, refs, diffusion=False, fp16=False, steps=5, speed=1.0, return_dur=False, parts=None, limit_pauses=True):
    """-> list of 24 kHz waveforms; with return_dur, list of (wave, frames per token [len(ids)+2], samples per frame).
    speed > 1 reads faster (durations / speed, as Kokoro's speed); a list gives one speed per sentence.
    limit_pauses: no pause inside a Vietnamese phrase (pauses.py); False gives the model's own lengths, to evaluate a checkpoint."""
    if isinstance(speed, (list, tuple)): speed = torch.tensor([list(speed) + [1.0] * max(0, 8 - len(speed))], device=refs.device).T
    make_pad_safe(m); dev = refs.device; n_real = len(ids_list); run = _pick(m, n_real)
    if m.get("fast") and not STANCE and 4 <= n_real < 8:                                  # old torch: fill up with copies of the shortest sentence
        k = min(range(n_real), key=lambda q: len(ids_list[q])); extra = 8 - n_real
        ids_list = list(ids_list) + [ids_list[k]] * extra; refs = torch.cat([refs, refs[k:k + 1].expand(extra, -1)])
    B = len(ids_list)
    L = torch.tensor([len(i) + 2 for i in ids_list], device=dev); T = _up(int(L.max()), 16)
    x = torch.zeros(B, T, dtype=torch.long, device=dev)
    for b, ids in enumerate(ids_list): x[b, 1:len(ids) + 1] = torch.tensor(ids, device=dev)
    tm = torch.arange(T, device=dev)[None, :] >= L[:, None]                               # True = padding
    with torch.autocast("cuda", dtype=torch.float16, enabled=fp16 and dev.type == "cuda"):
        bd = run("bert", x, attention_mask=(~tm).int())
        d_en = m.bert_encoder(bd).transpose(-1, -2)
        rs = refs
        if diffusion:
            rs = smp(noise=torch.randn((B, 1, 256), device=dev), embedding=bd, embedding_scale=1, features=refs, num_steps=steps).squeeze(1)
        s = rs[:, 128:]
        d = m.predictor.text_encoder(d_en, s, L, tm)
        dur = torch.sigmoid(m.predictor.duration_proj(_lstm(m.predictor.lstm, d, L, T))).sum(-1) / (speed[:B] if torch.is_tensor(speed) else speed)      # [B,T]
        if limit_pauses:
            at = [(b, k + 1) for b, ids in enumerate(ids_list) for k in last_sounds(ids)]             # token 0 is the sentence boundary
            if at:
                stop = torch.zeros(B, T, dtype=torch.bool); stop[tuple(zip(*at))] = True
                dur = torch.where(stop.to(dev), dur.clamp(max=LIMIT / (speed[:B] if torch.is_tensor(speed) else speed)), dur)
        pd = torch.round(dur).clamp(min=1).long().masked_fill(tm, 0)
        fr = pd.sum(1); Fm = _up(int(fr.max()), _step(B))
        cum = torch.cumsum(pd, 1)                                                         # frame j belongs to token k if cum[k-1] <= j < cum[k]
        j = torch.arange(Fm, device=dev)[None, None, :]
        aln = ((j >= (cum - pd)[:, :, None]) & (j < cum[:, :, None])).float()             # [B,T,F]
        C.fr = fr
        h = _lstm(m.predictor.shared, (d.transpose(-1, -2) @ aln).transpose(-1, -2), fr, Fm).transpose(-1, -2)
        F0, N = run("f0n", h, s)
        keep = torch.arange(2 * Fm, device=dev)[None, :] < 2 * fr[:, None]
        F0, N = F0 * keep, N * keep
        y = run("voice", m.text_encoder(x, L, tm) @ aln, F0, N, rs[:, :128], _source(m.decoder.generator, F0))
    if parts is not None: parts += [dict(pd=pd[b, :int(L[b])].cpu(), F0=F0[b, :2 * int(fr[b])].float().cpu(), N=N[b, :2 * int(fr[b])].float().cpu()) for b in range(n_real)]
    y = y.reshape(B, -1).float()
    hop = y.shape[1] // Fm
    out = [torch.from_numpy(clean_edges(y[b, : int(fr[b]) * hop].cpu().numpy(), pd[b, : int(L[b])].cpu().numpy(), ids_list[b], hop)) for b in range(n_real)]
    return [(out[b], pd[b, : int(L[b])].cpu(), hop) for b in range(n_real)] if return_dur else out
