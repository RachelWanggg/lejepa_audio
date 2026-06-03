"""Pre-synthesize all audio datasets to disk. Audio analog of prerender.py.

Three modes (mirror the Reacher pipeline so run_reacher.py changes stay minimal):
    eval  — i.i.d. Gaussian latents, single mel each, shared by all runs
    ou    — Gaussian source + OU pair channel (scheme A: OU on the FULL z vector)
    traj  — pairs subsampled from bounded "performance" trajectories (non-Gaussian source)

Scheme A: both views of a pair share all three latents up to OU correlation rho.
All three latents (pitch, timbre, loudness) are therefore recoverable; rho controls
how much they jitter between views.

Latents live in standardized space z ~ R^3 (zero mean, unit var) — exactly what the
linear probe R²(h->z) is scored against, matching reacher (which saves standard-normal
qpos). LATENT_SPEC maps standardized z to physical synthesis params.

Usage:
    python make_dataset.py eval
    python make_dataset.py ou   --rho 0.95
    python make_dataset.py traj --delta 8

Storage contract per directory:
    {z_t,z_tp1}.npy        (N, 3)            float32  standardized latents
    {mel_t,mel_tp1}.npy    (N, 1, 128, T)    float32  log-mel spectrograms
    mel_mean, mel_std      (128,)            float32  per-mel-bin train stats
    meta.json
(eval dir uses z.npy / mel.npy instead of the _t/_tp1 pair.)
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import skew, kurtosis, pearsonr

from synth import z_to_mel, N_MELS

# Standardized z (dim) -> physical param: phys = mean + std * z, then optional clip.
# pitch:   3σ -> midi 48..84  (C3..C6)
# timbre:  bright(0.2) .. dark(1.4), clipped positive
# loudness: dB gain centered at -6
LATENT_SPEC = [
    {"name": "pitch",    "mean": 66.0, "std": 6.0, "clip": None},
    {"name": "timbre",   "mean": 0.8,  "std": 0.2, "clip": (0.05, None)},
    {"name": "loudness", "mean": -6.0, "std": 4.0, "clip": None},
]
N_LATENT = len(LATENT_SPEC)


def standardized_to_physical(z):
    """(M, 3) standardized -> (M, 3) physical params."""
    phys = np.empty_like(z)
    for i, s in enumerate(LATENT_SPEC):
        col = s["mean"] + s["std"] * z[:, i]
        if s["clip"] is not None:
            lo, hi = s["clip"]
            col = np.clip(col, lo, hi)
        phys[:, i] = col
    return phys


def synth_batch(z_std):
    """(M, 3) standardized latents -> (M, 1, N_MELS, T) log-mel."""
    phys = standardized_to_physical(z_std)
    mels = []
    for m in range(len(phys)):
        mel = z_to_mel(phys[m, 0], phys[m, 1], phys[m, 2])  # (N_MELS, T)
        mels.append(mel)
        if (m + 1) % 2000 == 0:
            print(f"    synthesized {m + 1}/{len(phys)}")
    return np.stack(mels)[:, None, :, :].astype(np.float32)  # add channel dim


def per_bin_stats(mel):
    """Per-mel-bin mean/std over (samples, channel, time). mel: (M,1,F,T) -> (F,)."""
    mean = mel.mean(axis=(0, 1, 3))
    std = mel.std(axis=(0, 1, 3)) + 1e-6
    return mean.astype(np.float32), std.astype(np.float32)


def save_pair_dataset(out_dir, z_t, z_tp1, mel_t, mel_tp1, meta):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "z_t.npy", z_t)
    np.save(out_dir / "z_tp1.npy", z_tp1)
    np.save(out_dir / "mel_t.npy", mel_t)
    np.save(out_dir / "mel_tp1.npy", mel_tp1)
    mean, std = per_bin_stats(mel_t)
    np.save(out_dir / "mel_mean.npy", mean)
    np.save(out_dir / "mel_std.npy", std)
    meta["mel_mean_avg"] = float(mean.mean())
    meta["mel_std_avg"] = float(std.mean())
    with open(out_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    gb = sum((out_dir / f"{n}.npy").stat().st_size
             for n in ["mel_t", "mel_tp1", "z_t", "z_tp1"]) / 1e9
    print(f"  Saved {len(z_t)} pairs to {out_dir} ({gb:.2f} GB)")


def latent_diagnostics(z_t, z_tp1):
    """Per-latent pair correlation + marginal non-Gaussianity (skew/kurtosis)."""
    diag = {}
    for i, s in enumerate(LATENT_SPEC):
        r, _ = pearsonr(z_t[:, i], z_tp1[:, i])
        diag[f"rho_{s['name']}"] = float(r)
        diag[f"skew_{s['name']}"] = float(skew(z_t[:, i]))
        diag[f"kurtosis_{s['name']}"] = float(kurtosis(z_t[:, i]))
    return diag


# ── eval ─────────────────────────────────────────────────────────────────────

def make_eval(args):
    out_dir = Path(args.data_root) / "eval"
    if (out_dir / "mel.npy").exists() and not args.force:
        print(f"Eval exists at {out_dir}, skipping (use --force)")
        return
    rng = np.random.default_rng(args.eval_seed)
    z = rng.standard_normal((args.n_eval, N_LATENT)).astype(np.float32)
    print(f"Synthesizing {args.n_eval} eval mels...")
    mel = synth_batch(z)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "z.npy", z)
    np.save(out_dir / "mel.npy", mel)
    mean, std = per_bin_stats(mel)
    np.save(out_dir / "mel_mean.npy", mean)
    np.save(out_dir / "mel_std.npy", std)
    with open(out_dir / "meta.json", "w") as f:
        json.dump({"n_eval": args.n_eval, "seed": args.eval_seed,
                   "latents": [s["name"] for s in LATENT_SPEC]}, f, indent=2)
    print(f"  Saved to {out_dir}")


# ── ou ───────────────────────────────────────────────────────────────────────

def make_ou(args):
    rho = args.rho
    out_dir = Path(args.data_root) / "ou" / f"rho={rho:.2f}"
    if (out_dir / "mel_t.npy").exists() and not args.force:
        print(f"OU rho={rho} exists, skipping (use --force)")
        return
    N = args.n_train
    rng = np.random.default_rng(args.render_seed)
    z_t = rng.standard_normal((N, N_LATENT)).astype(np.float32)
    eps = rng.standard_normal((N, N_LATENT)).astype(np.float32)
    z_tp1 = (rho * z_t + np.sqrt(1 - rho**2) * eps).astype(np.float32)

    diag = latent_diagnostics(z_t, z_tp1)
    print(f"OU rho={rho}: synthesizing {2 * N} mels...")
    print(f"  measured pair rho: " +
          ", ".join(f"{s['name']}={diag['rho_' + s['name']]:.3f}" for s in LATENT_SPEC))
    mel_t = synth_batch(z_t)
    mel_tp1 = synth_batch(z_tp1)
    meta = {"type": "ou", "rho": rho, "n": N, "seed": args.render_seed,
            "latents": [s["name"] for s in LATENT_SPEC], **diag}
    save_pair_dataset(out_dir, z_t, z_tp1, mel_t, mel_tp1, meta)


# ── traj ─────────────────────────────────────────────────────────────────────

def sample_styles(n, n_styles, blob_std, center_scale, rng):
    """Non-Gaussian source: mixture of n_styles tight blobs ('fixed playing styles').

    Centers spread on a unit-variance scale; each sample sits near one style. The
    aggregate marginal is multimodal/non-Gaussian — the regime where the paper says
    linear identifiability degrades. Returns (n, N_LATENT) with ~unit variance.
    """
    centers = rng.standard_normal((n_styles, N_LATENT)) * center_scale
    assign = rng.integers(0, n_styles, size=n)
    z = centers[assign] + blob_std * rng.standard_normal((n, N_LATENT))
    z = (z - z.mean(0)) / (z.std(0) + 1e-8)  # standardize to unit variance
    return z.astype(np.float32)


def make_traj(args):
    """Non-Gaussian 'concentrated styles' source + the SAME OU pair channel as make_ou.

    Differs from the OU dataset ONLY in the source distribution (mixture of styles vs
    Gaussian), at matched rho — a clean test of the paper's Gaussian-uniqueness claim.
    """
    rho = args.rho
    out_dir = Path(args.data_root) / "traj" / f"rho={rho:.2f}"
    if (out_dir / "mel_t.npy").exists() and not args.force:
        print(f"Traj rho={rho} exists, skipping")
        return

    N = args.n_train
    rng = np.random.default_rng(args.render_seed)
    z_t = sample_styles(N, args.n_styles, args.blob_std, args.center_scale, rng)
    eta = sample_styles(N, args.n_styles, args.blob_std, args.center_scale, rng)
    z_tp1 = (rho * z_t + np.sqrt(1 - rho**2) * eta).astype(np.float32)

    diag = latent_diagnostics(z_t, z_tp1)
    print(f"traj rho={rho}: {args.n_styles} styles, {N} pairs, synthesizing {2 * N} mels...")
    print(f"  measured pair rho: " +
          ", ".join(f"{s['name']}={diag['rho_' + s['name']]:.3f}" for s in LATENT_SPEC))
    print(f"  marginal kurtosis (Gaussian=0): " +
          ", ".join(f"{s['name']}={diag['kurtosis_' + s['name']]:.2f}" for s in LATENT_SPEC))
    mel_t = synth_batch(z_t)
    mel_tp1 = synth_batch(z_tp1)
    meta = {"type": "traj", "rho": rho, "n_styles": args.n_styles,
            "blob_std": args.blob_std, "n": N, "seed": args.render_seed,
            "latents": [s["name"] for s in LATENT_SPEC], **diag}
    save_pair_dataset(out_dir, z_t, z_tp1, mel_t, mel_tp1, meta)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="mode", required=True)
    for name in ["eval", "ou", "traj"]:
        sp = sub.add_parser(name)
        sp.add_argument("--data_root", type=str, default="data/audio")
        sp.add_argument("--force", action="store_true")
        sp.add_argument("--render_seed", type=int, default=9999)
    sub.choices["eval"].add_argument("--n_eval", type=int, default=4000)
    sub.choices["eval"].add_argument("--eval_seed", type=int, default=8888)
    sub.choices["ou"].add_argument("--rho", type=float, required=True)
    sub.choices["ou"].add_argument("--n_train", type=int, default=20000)
    sub.choices["traj"].add_argument("--rho", type=float, default=0.95)
    sub.choices["traj"].add_argument("--n_train", type=int, default=20000)
    sub.choices["traj"].add_argument("--n_styles", type=int, default=8)
    sub.choices["traj"].add_argument("--blob_std", type=float, default=0.15)
    sub.choices["traj"].add_argument("--center_scale", type=float, default=1.0)

    args = p.parse_args()
    {"eval": make_eval, "ou": make_ou, "traj": make_traj}[args.mode](args)


if __name__ == "__main__":
    main()
