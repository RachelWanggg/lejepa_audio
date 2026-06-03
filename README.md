# LeJEPA for Musical Timbre Disentanglement

Applying LeJEPA's **linear-identifiability** framework to audio: can a self-supervised
encoder linearly recover the latent factors (**pitch, timbre, loudness**) of synthesized
music from its mel spectrogram?

This project replaces the robot-joint / pixel observations of the original LeJEPA
identifiability study with **continuous timbre latents → mel spectrograms**, and tests
whether the theory's central claim — *linear identifiability holds for a Gaussian latent
source and degrades otherwise* — carries over to the audio domain.

## Result

Trained at ρ = 0.9, n = 8000, 3 seeds. Linear-probe R²(embedding → latent):

| latent | OU source (Gaussian) | trajectory source (non-Gaussian) |
|--------|----------------------|----------------------------------|
| pitch    | 0.988 ± 0.002 | 0.314 ± 0.367 |
| timbre   | 0.984 ± 0.001 | 0.593 ± 0.073 |
| loudness | 0.983 ± 0.002 | 0.740 ± 0.086 |
| **overall** | **0.985 ± 0.001** | **0.549 ± 0.090** |

LeJEPA linearly recovers all three latents under a Gaussian source; under a non-Gaussian
source recovery collapses and becomes unstable across seeds (pitch, the most nonlinear
factor, is lost erratically) — reproducing the paper's Gaussian-uniqueness claim in audio.

## Usage

```bash
pip install -r requirements.txt
cd experiments/lejepa_audio

# 1. synthesize datasets (latents -> mel spectrograms)
python make_dataset.py eval
python make_dataset.py ou   --rho 0.90
python make_dataset.py traj --rho 0.90

# 2. train + evaluate (per-latent linear probe R²)
python train.py --data_dir data/audio/ou/rho=0.90
python train.py --data_dir data/audio/traj/rho=0.90

# 3. visualize (true-vs-reconstructed probe, PCA, or both)
python visualize.py --ckpt results/audio/<run>/checkpoint.pt --mode both
```

## Layout

```
experiments/
├── lejepa_audio/        # this project
│   ├── synth.py         # additive synthesis: latents -> mel (the nonlinear mixing g)
│   ├── make_dataset.py  # OU (Gaussian) and trajectory (non-Gaussian) datasets
│   ├── model.py         # mel-spectrogram CNN encoder
│   ├── train.py         # LeJEPA training + linear-probe evaluation
│   ├── visualize.py     # probe / PCA figures
│   └── sanity_check.py  # synthesis verification
└── lejepa_id/           # reused, unchanged, from the original LeJEPA project (see below)
    ├── losses.py        # SIGReg + alignment objective
    └── metrics.py       # R² linear-identifiability metric
```

## Attribution

This work **builds on** [klindtlab/lejepa-identifiability](https://github.com/klindtlab/lejepa-identifiability)
(MIT © 2026 David Klindt, Yann LeCun, Randall Balestriero). The LeJEPA objective
(`experiments/lejepa_id/losses.py`) and identifiability metric (`metrics.py`) are reused
unchanged and credited to the original authors; the audio formulation, data synthesis,
encoder, and experiments (`experiments/lejepa_audio/`) are new. See `LICENSE` (original MIT).

```bibtex
@article{klindt2026lejepa,
  title   = {When Does LeJEPA Learn a World Model?},
  author  = {Klindt, David and LeCun, Yann and Balestriero, Randall},
  journal = {arXiv preprint arXiv:2605.26379},
  year    = {2026}
}
```
