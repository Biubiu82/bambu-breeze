"""infer_st2 (09/12) -- F7: audio from a StyleTTS2 checkpoint for the ear/metric gates.

  recon : gate 2 (stage 1). Real clip + its ids -> aligner -> text_encoder @ s2s_attn, F0/N from the clip (JDC, log_norm),
          style from the clip -> decoder. Exactly the validation path of train_first.py.
  tts   : gate 3 (stage 2). ids + ONE real reference clip of the voice -> ref_s = [style_encoder | predictor_encoder]
          (single clip, never an average: voicepack lesson 16/10) -> PL-BERT -> predictor (durations, F0, N) -> decoder.
          Deterministic Kokoro path (oracle 2a proved it equals KModel.forward_with_tokens); --diffusion uses the
          stage-2 sampler with the reference as features (5 steps, as train_second validation).

    python infer_st2.py --config CFG.yml --ckpt CKPT.pth --items items.jsonl --out DIR [--mode tts|recon] [--diffusion]
items.jsonl: {"id": .., "lang": "vi", "text": ".." | "ids": [..], "ref": "ref.wav", "wav": "clip.wav" (recon)}
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

HERE = Path(__file__).resolve().parent
ST2 = HERE / "st2"


def load_wave(p):
    w, sr = sf.read(p, dtype="float32")
    if w.ndim > 1:
        w = w.mean(1)
    if sr != 24000:
        import librosa
        w = librosa.resample(w, orig_sr=sr, target_sr=24000)
    from meldataset import may_trim                                  # M18: same edge trim as training (MAY_TRIM_SEC)
    w = may_trim(w)
    return np.concatenate([np.zeros(5000, np.float32), w, np.zeros(5000, np.float32)])  # = meldataset._load_tensor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--ckpt", required=True)
    ap.add_argument("--items", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="tts", choices=["tts", "recon"]); ap.add_argument("--diffusion", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    sys.path.insert(0, str(ST2)); sys.path.insert(0, str(HERE.parent / "src")); sys.path.insert(0, str(HERE.parent))
    cwd = os.getcwd(); os.chdir(ST2)
    import yaml
    from models import build_model, load_ASR_models, load_F0_models, load_checkpoint
    from Utils.PLBERT.util import load_plbert
    from meldataset import preprocess
    from utils import recursive_munch, log_norm, length_to_mask
    cfg = yaml.safe_load(open(Path(cwd) / a.config))
    mp = recursive_munch(cfg["model_params"])
    model = build_model(mp, load_ASR_models(cfg["ASR_path"], cfg["ASR_config"]), load_F0_models(cfg["F0_path"]),
                        load_plbert(cfg["PLBERT_dir"]))
    model, _, ep, it = load_checkpoint(model, None, str(Path(cwd) / a.ckpt), allow_missing_blocks=("diffusion",) if a.mode == "recon" else ())
    os.chdir(cwd)
    dev = a.device
    for k in model:
        model[k].eval().to(dev)
    from may_kokoro.tokens import encode_ids
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sampler = None
    if a.diffusion:
        from Modules.diffusion.sampler import DiffusionSampler, ADPM2Sampler, KarrasSchedule
        sampler = DiffusionSampler(model.diffusion.diffusion, sampler=ADPM2Sampler(),
                                   sigma_schedule=KarrasSchedule(sigma_min=0.0001, sigma_max=3.0, rho=9.0), clamp=False)
    log = []
    for line in open(a.items, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        ids = r.get("ids") or encode_ids(r["text"], "vi" if r["lang"] == "vi-en" else r["lang"])
        x = torch.LongTensor([[0, *ids, 0]]).to(dev)
        L = torch.LongTensor([x.shape[1]]).to(dev)
        tm = length_to_mask(L).to(dev)
        torch.manual_seed(0)
        with torch.no_grad():
            if a.mode == "recon":
                gt = preprocess(load_wave(r["wav"])).to(dev)                       # [1, 80, T]
                gt = gt[..., : gt.shape[-1] - gt.shape[-1] % 2]
                ml = torch.LongTensor([gt.shape[-1]]).to(dev)
                mask = length_to_mask(ml // 2).to(dev)
                _, _, att = model.text_aligner(gt, mask, x)
                att = att.transpose(-1, -2)[..., 1:].transpose(-1, -2)
                en = model.text_encoder(x, L, tm) @ att
                F0, _, _ = model.pitch_extractor(gt.unsqueeze(1))
                y = model.decoder(en, F0.reshape(1, -1), log_norm(gt.unsqueeze(1)).squeeze(1), model.style_encoder(gt.unsqueeze(1)))
            else:
                ref = preprocess(load_wave(r["ref"])).to(dev)
                ref_s = torch.cat([model.style_encoder(ref.unsqueeze(1)), model.predictor_encoder(ref.unsqueeze(1))], dim=1)
                bd = model.bert(x, attention_mask=(~tm).int())
                d_en = model.bert_encoder(bd).transpose(-1, -2)
                if sampler is not None:
                    ref_s = sampler(noise=torch.randn((1, 256)).unsqueeze(1).to(dev), embedding=bd, embedding_scale=1,
                                    features=ref_s, num_steps=5).squeeze(1)
                s = ref_s[:, 128:]
                d = model.predictor.text_encoder(d_en, s, L, tm)
                h, _ = model.predictor.lstm(d)
                dur = torch.sigmoid(model.predictor.duration_proj(h)).sum(-1)
                pd = torch.round(dur).clamp(min=1).long().squeeze(0)
                idx = torch.repeat_interleave(torch.arange(x.shape[1], device=dev), pd)
                aln = torch.zeros((x.shape[1], idx.shape[0]), device=dev)
                aln[idx, torch.arange(idx.shape[0])] = 1
                aln = aln.unsqueeze(0)
                F0, N = model.predictor.F0Ntrain(d.transpose(-1, -2) @ aln, s)
                y = model.decoder(model.text_encoder(x, L, tm) @ aln, F0, N, ref_s[:, :128])
        w = y.squeeze().float().cpu().numpy()
        sf.write(out / f"{r['id']}.wav", w, 24000)
        log.append({"id": r["id"], "sec": round(len(w) / 24000, 2), "n_ids": len(ids), "ckpt_epoch": ep, "mode": a.mode})
        print("WAV", log[-1], flush=True)
    (out / "infer_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    print("INFER_DONE", len(log))


if __name__ == "__main__":
    main()
