import torch
def maximum_path(*a, **k):
    raise NotImplementedError("not needed for recon inference")
def mask_from_lens(attn, in_lens, out_lens):
    # same definition as resemble-ai/monotonic_align
    in_lens = in_lens.to(attn.device); out_lens = out_lens.to(attn.device)
    mask = torch.zeros_like(attn)
    for b in range(attn.shape[0]):
        mask[b, :in_lens[b], :out_lens[b]] = 1
    return mask
