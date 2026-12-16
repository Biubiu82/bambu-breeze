# Batched Bambu inference (B sentences in one GPU pass): PL-BERT, diffusion style, durations, F0/N, decoder all batched.
# Each item is trimmed to its own length afterwards. Same maths as infer_st2 --mode tts --diffusion for B = 1.
import torch


def length_to_mask(L):
    return torch.arange(int(L.max()), device=L.device)[None, :] >= L[:, None]       # True = padding


@torch.no_grad()
def synth_batch(m, smp, ids_list, refs, diffusion=True, fp16=False, steps=5):
    dev = refs.device; B = len(ids_list)
    L = torch.tensor([len(i) + 2 for i in ids_list], device=dev); T = int(L.max())
    x = torch.zeros(B, T, dtype=torch.long, device=dev)
    for b, ids in enumerate(ids_list): x[b, 1:len(ids) + 1] = torch.tensor(ids, device=dev)
    tm = length_to_mask(L)
    with torch.autocast("cuda", dtype=torch.float16, enabled=fp16 and dev.type == "cuda"):
        bd = m.bert(x, attention_mask=(~tm).int())
        d_en = m.bert_encoder(bd).transpose(-1, -2)
        rs = refs
        if diffusion:
            rs = smp(noise=torch.randn((B, 1, 256), device=dev), embedding=bd, embedding_scale=1, features=refs, num_steps=steps).squeeze(1)
        s = rs[:, 128:]
        d = m.predictor.text_encoder(d_en, s, L, tm)
        h, _ = m.predictor.lstm(d)
        dur = torch.sigmoid(m.predictor.duration_proj(h)).sum(-1)                        # [B,T]
        pd = torch.round(dur).clamp(min=1).long().masked_fill(tm, 0)
        fr = pd.sum(1); Fm = int(fr.max())
        cum = torch.cumsum(pd, 1)                                                         # frame j belongs to token k if cum[k-1] <= j < cum[k]
        j = torch.arange(Fm, device=dev)[None, None, :]
        aln = ((j >= (cum - pd)[:, :, None]) & (j < cum[:, :, None])).float()             # [B,T,F]
        F0, N = m.predictor.F0Ntrain(d.transpose(-1, -2) @ aln, s)
        y = m.decoder(m.text_encoder(x, L, tm) @ aln, F0, N, rs[:, :128])
    y = y.reshape(B, -1).float()
    hop = y.shape[1] // Fm
    return [y[b, : int(fr[b]) * hop].cpu() for b in range(B)]
