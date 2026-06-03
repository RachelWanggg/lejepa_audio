"""Step 5: visualize a trained encoder's embedding.

Two modes:
  probe (default) — per-latent scatter of true z vs linear-probe prediction ẑ from the
                    embedding. Points on the diagonal = linearly identifiable. Shows all
                    latents (no dimension dropped), so it's the clearest OU-vs-Traj view.
  pca            — PCA the embedding to 2D, color by each latent. Note: with embed_dim=3
                    and 3 latents, one latent's axis falls on the dropped PC3 and looks
                    washed out — that's a projection artifact, not a training failure.

Usage:
    python visualize.py --ckpt results/audio/<run>/checkpoint.pt --data_root data/audio
    python visualize.py --ckpt ... --mode pca
"""

import argparse
import os

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression

from model import make_audio_encoder

LATENT_NAMES = ["pitch", "timbre", "loudness"]


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def normalize(mel, mean, std):
    return (mel - mean[None, None, :, None]) / (std[None, None, :, None] + 1e-6)


@torch.no_grad()
def embed(encoder, mel, device, bs=512):
    encoder.eval()
    out = []
    for i in range(0, len(mel), bs):
        x = torch.from_numpy(mel[i:i + bs]).to(device)
        out.append(encoder(x).cpu().numpy())
    return np.concatenate(out)


def plot_probe(h, z, tag, out):
    """True z vs linear-probe prediction, per latent. Fit/plot split to avoid optimism."""
    n = len(h)
    cut = int(0.6 * n)
    h_fit, h_plot = h[:cut], h[cut:]
    z_fit, z_plot = z[:cut], z[cut:]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    for ax, i, name in zip(axes, range(len(LATENT_NAMES)), LATENT_NAMES):
        reg = LinearRegression().fit(h_fit, z_fit[:, i])
        pred = reg.predict(h_plot)
        r2 = reg.score(h_plot, z_plot[:, i])
        ax.scatter(z_plot[:, i], pred, s=8, alpha=0.5)
        lim = [min(z_plot[:, i].min(), pred.min()), max(z_plot[:, i].max(), pred.max())]
        ax.plot(lim, lim, "r--", lw=1)
        ax.set_title(f"{name}   R²={r2:.3f}")
        ax.set_xlabel(f"true {name} (z)"); ax.set_ylabel(f"linear recon (ẑ)")
    fig.suptitle(f"Linear identifiability — {tag}")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print(f"saved {out}")


def plot_pca(h, z, tag, out):
    h2d = PCA(n_components=2).fit_transform(h)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, i, name in zip(axes, range(len(LATENT_NAMES)), LATENT_NAMES):
        sc = ax.scatter(h2d[:, 0], h2d[:, 1], c=z[:, i], cmap="viridis", s=8)
        ax.set_title(f"colored by {name}")
        ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
        fig.colorbar(sc, ax=ax)
    fig.suptitle(f"Embedding PCA — {tag}")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print(f"saved {out}")


def plot_both(h, z, tag, out):
    """Two-row comparison: top = PCA (colored by latent), bottom = probe (true vs recon)."""
    h2d = PCA(n_components=2).fit_transform(h)
    n = len(h)
    cut = int(0.6 * n)
    h_fit, h_plot, z_fit, z_plot = h[:cut], h[cut:], z[:cut], z[cut:]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8.5))
    for j, name in enumerate(LATENT_NAMES):
        # top: PCA scatter colored by this latent
        ax = axes[0, j]
        sc = ax.scatter(h2d[:, 0], h2d[:, 1], c=z[:, j], cmap="viridis", s=8)
        ax.set_title(f"PCA — colored by {name}")
        ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
        fig.colorbar(sc, ax=ax)
        # bottom: probe true vs linear recon
        ax = axes[1, j]
        reg = LinearRegression().fit(h_fit, z_fit[:, j])
        pred = reg.predict(h_plot)
        r2 = reg.score(h_plot, z_plot[:, j])
        ax.scatter(z_plot[:, j], pred, s=8, alpha=0.5)
        lim = [min(z_plot[:, j].min(), pred.min()), max(z_plot[:, j].max(), pred.max())]
        ax.plot(lim, lim, "r--", lw=1)
        ax.set_title(f"probe — {name}   R²={r2:.3f}")
        ax.set_xlabel(f"true {name} (z)"); ax.set_ylabel("linear recon (ẑ)")
    fig.suptitle(f"PCA (top) vs linear probe (bottom) — {tag}")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print(f"saved {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data_root", default="data/audio")
    p.add_argument("--mode", choices=["probe", "pca", "both"], default="probe")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    device = pick_device()
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    encoder = make_audio_encoder(embed_dim=ckpt["embed_dim"], device=device)
    encoder.load_state_dict(ckpt["encoder_state_dict"])

    mean, std = ckpt["mel_mean"], ckpt["mel_std"]
    z = np.load(f"{args.data_root}/eval/z.npy")
    mel = normalize(np.load(f"{args.data_root}/eval/mel.npy"), mean, std).astype(np.float32)
    h = embed(encoder, mel, device)

    tag = os.path.basename(os.path.dirname(args.ckpt))
    names = {"probe": "embedding_probe.png", "pca": "embedding_pca.png",
             "both": "embedding_both.png"}
    out = args.out or os.path.join(os.path.dirname(args.ckpt), names[args.mode])
    {"probe": plot_probe, "pca": plot_pca, "both": plot_both}[args.mode](h, z, tag, out)


if __name__ == "__main__":
    main()
