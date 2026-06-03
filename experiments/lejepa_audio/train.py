"""Train LeJEPA on pre-synthesized audio mel datasets, evaluate linear identifiability.

Audio counterpart of run_reacher.py. Reuses the upstream LeJEPA losses (SIGReg +
alignment) unchanged; swaps the CNN for the mel encoder; reports per-latent R²
(pitch / timbre / loudness) via a linear probe with a proper train/test split.

Usage:
    python train.py --data_dir data/audio/ou/rho=0.95
    python train.py --data_dir data/audio/traj/rho=0.95 --lamb 0.05 --seed 0
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from sklearn.linear_model import LinearRegression

# Make the upstream LeJEPA library importable (lejepa_id lives one level up).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lejepa_id.losses import SIGReg, alignment_loss  # noqa: E402
from lejepa_id.metrics import bidirectional_r2  # noqa: E402

from model import make_audio_encoder  # noqa: E402

LATENT_NAMES = ["pitch", "timbre", "loudness"]


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ── data ─────────────────────────────────────────────────────────────────────

def normalize(mel, mean, std):
    """mel: (N,1,128,T); mean/std: (128,) per mel-bin."""
    return (mel - mean[None, None, :, None]) / (std[None, None, :, None] + 1e-6)


def load_pairs(data_dir):
    z_t = np.load(f"{data_dir}/z_t.npy")
    z_tp1 = np.load(f"{data_dir}/z_tp1.npy")
    mean = np.load(f"{data_dir}/mel_mean.npy")
    std = np.load(f"{data_dir}/mel_std.npy")
    mel_t = normalize(np.load(f"{data_dir}/mel_t.npy"), mean, std).astype(np.float32)
    mel_tp1 = normalize(np.load(f"{data_dir}/mel_tp1.npy"), mean, std).astype(np.float32)
    return mel_t, mel_tp1, z_t, z_tp1, mean, std


def load_eval(eval_dir, mean, std):
    z = np.load(f"{eval_dir}/z.npy")
    mel = normalize(np.load(f"{eval_dir}/mel.npy"), mean, std).astype(np.float32)
    return mel, z


# ── train ────────────────────────────────────────────────────────────────────

@torch.no_grad()
def embed(encoder, mel, device, bs=512):
    encoder.eval()
    out = []
    for i in range(0, len(mel), bs):
        x = torch.from_numpy(mel[i:i + bs]).to(device)
        out.append(encoder(x).cpu().numpy())
    return np.concatenate(out)


def train(encoder, mel_t, mel_tp1, eval_mel, eval_z, lamb, epochs, bs, lr, device):
    sigreg = SIGReg().to(device)
    opt = torch.optim.AdamW(encoder.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = len(mel_t)
    log = {"align": [], "sigreg": [], "total": [], "r2_hz": []}

    for ep in range(epochs):
        encoder.train()
        perm = np.random.permutation(n)
        al, sg, to = [], [], []
        for i in range(0, n - bs + 1, bs):
            idx = perm[i:i + bs]
            xt = torch.from_numpy(mel_t[idx]).to(device)
            xtp1 = torch.from_numpy(mel_tp1[idx]).to(device)
            h = torch.stack([encoder(xt), encoder(xtp1)], dim=0)  # (2, B, N)
            L_align = alignment_loss(h)
            L_sig = sigreg(h)
            loss = lamb * L_sig + (1 - lamb) * L_align
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
            opt.step()
            al.append(L_align.item()); sg.append(L_sig.item()); to.append(loss.item())
        sched.step()

        h_eval = embed(encoder, eval_mel, device)
        _, r2_hz = bidirectional_r2(
            torch.from_numpy(eval_z), torch.from_numpy(h_eval))
        log["align"].append(float(np.mean(al)))
        log["sigreg"].append(float(np.mean(sg)))
        log["total"].append(float(np.mean(to)))
        log["r2_hz"].append(r2_hz)
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"  epoch {ep+1:3d}/{epochs}  align={log['align'][-1]:.4f}  "
                  f"sig={log['sigreg'][-1]:.2f}  R²(h→z)={r2_hz:.4f}")
    return log


def final_eval(encoder, fit_mel, fit_z, eval_mel, eval_z, device):
    """Linear probe with train/test split. Overall + per-latent R²(h→z)."""
    h_fit = embed(encoder, fit_mel, device)
    h_eval = embed(encoder, eval_mel, device)
    reg = LinearRegression().fit(h_fit, fit_z)
    r2_hz = reg.score(h_eval, eval_z)
    r2_zh = LinearRegression().fit(fit_z, h_fit).score(eval_z, h_eval)
    per = {}
    for i, name in enumerate(LATENT_NAMES):
        ri = LinearRegression().fit(h_fit, fit_z[:, i]).score(h_eval, eval_z[:, i])
        per[name] = float(ri)
    return {"r2_hz": float(r2_hz), "r2_zh": float(r2_zh), "r2_hz_per": per}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--data_root", default="data/audio")
    p.add_argument("--out", default="results/audio")
    p.add_argument("--embed_dim", type=int, default=3)
    p.add_argument("--lamb", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    device = pick_device()
    print(f"Device: {device}  |  data: {args.data_dir}")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    mel_t, mel_tp1, z_t, z_tp1, mean, std = load_pairs(args.data_dir)
    eval_mel, eval_z = load_eval(f"{args.data_root}/eval", mean, std)
    print(f"  train pairs: {len(mel_t)}  |  eval: {len(eval_mel)}")

    encoder = make_audio_encoder(embed_dim=args.embed_dim, device=device)
    log = train(encoder, mel_t, mel_tp1, eval_mel, eval_z,
                args.lamb, args.epochs, args.batch_size, args.lr, device)

    n_fit = min(5000, len(mel_t))
    metrics = final_eval(encoder, mel_t[:n_fit], z_t[:n_fit], eval_mel, eval_z, device)

    print(f"\n  R²(h→z) overall = {metrics['r2_hz']:.4f}")
    for name in LATENT_NAMES:
        print(f"    {name:9s}: R² = {metrics['r2_hz_per'][name]:.4f}")

    with open(f"{args.data_dir}/meta.json") as f:
        data_meta = json.load(f)
    result = {"data_dir": args.data_dir, "lamb": args.lamb, "seed": args.seed,
              "embed_dim": args.embed_dim, **metrics,
              "data_type": data_meta.get("type"), "rho": data_meta.get("rho"),
              "best_r2_during_training": max(log["r2_hz"]), "log": log}

    label = args.data_dir.replace("/", "_")
    run_dir = f"{args.out}/{label}_lamb={args.lamb:.0e}_seed={args.seed}"
    os.makedirs(run_dir, exist_ok=True)
    with open(f"{run_dir}/result.json", "w") as f:
        json.dump(result, f, indent=2)
    torch.save({"encoder_state_dict": encoder.state_dict(),
                "embed_dim": args.embed_dim,
                "mel_mean": mean, "mel_std": std}, f"{run_dir}/checkpoint.pt")
    print(f"\n  saved {run_dir}/result.json + checkpoint.pt")


if __name__ == "__main__":
    main()
