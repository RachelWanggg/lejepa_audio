"""Sanity check for synth.py: render a grid of mels and verify the latents move the
spectrogram the way we expect. Saves a PNG; prints quantitative checks.

Verify:
    pitch up   -> spectral energy (centroid) moves up
    timbre up  -> harmonics decay faster -> centroid moves down (darker)
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from synth import synthesize_note, wave_to_mel, SR, HOP

PITCHES = [48, 60, 72, 84]      # C3, C4, C5, C6
TIMBRES = [0.1, 0.5, 1.5]       # bright -> dark
LOUDNESS_DB = 0.0


def spectral_centroid_hz(wave):
    import librosa
    return float(librosa.feature.spectral_centroid(y=wave, sr=SR, hop_length=HOP).mean())


def main():
    out_dir = os.path.join(os.path.dirname(__file__), "sanity_out")
    os.makedirs(out_dir, exist_ok=True)

    fig, axes = plt.subplots(len(TIMBRES), len(PITCHES), figsize=(3 * len(PITCHES), 3 * len(TIMBRES)))
    centroids = np.zeros((len(TIMBRES), len(PITCHES)))

    for i, decay in enumerate(TIMBRES):
        for j, pitch in enumerate(PITCHES):
            wave = synthesize_note(pitch, decay, LOUDNESS_DB)
            mel = wave_to_mel(wave)
            centroids[i, j] = spectral_centroid_hz(wave)
            ax = axes[i, j]
            ax.imshow(mel, origin="lower", aspect="auto", cmap="magma")
            ax.set_title(f"midi={pitch} decay={decay}", fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(f"decay={decay}", fontsize=9)

    fig.suptitle("mel spectrograms: pitch (cols) x timbre decay (rows)")
    fig.tight_layout()
    png = os.path.join(out_dir, "mel_grid.png")
    fig.savefig(png, dpi=110)
    print(f"saved {png}")

    # Quantitative checks
    print("\nspectral centroid (Hz) [rows=timbre decay, cols=pitch]:")
    print(np.round(centroids, 1))

    pitch_up = np.all(np.diff(centroids, axis=1) > 0)
    timbre_down = np.all(np.diff(centroids, axis=0) < 0)
    print(f"\n[check] pitch up   -> centroid up   across all rows: {pitch_up}")
    print(f"[check] timbre up  -> centroid down across all cols: {timbre_down}")
    assert pitch_up,  "pitch did not monotonically raise spectral centroid"
    assert timbre_down, "timbre decay did not monotonically lower spectral centroid"
    print("\nPASS: latents move the spectrogram as expected.")


if __name__ == "__main__":
    main()
