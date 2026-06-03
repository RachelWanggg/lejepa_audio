"""Controlled additive synthesis: continuous latents z -> single-note mel spectrogram.

This is the audio analog of the Reacher renderer (lejepa_id/reacher.py): a nonlinear
mixing g that maps interpretable continuous latents to a high-dimensional observation.

Latents (all continuous, the regime LeJEPA identifiability theory applies to):
    pitch_midi   : MIDI note number. C3=48 ... C6=84.
    timbre_decay : harmonic amplitude decay rate. amp(k) ~ exp(-decay * (k-1)).
                   small -> bright (many harmonics), large -> dark (fundamental-heavy).
    loudness_db  : overall gain in dB (0 = full scale, negative = quieter).

Observation: log-mel spectrogram, (N_MELS, T). 22050 Hz, 1.0 s, 128 mel bins.
"""

import numpy as np
import librosa

SR = 22050
DUR = 1.0
N_MELS = 128
N_FFT = 2048
HOP = 512


def midi_to_hz(pitch_midi):
    return 440.0 * 2.0 ** ((pitch_midi - 69.0) / 12.0)


def synthesize_note(pitch_midi, timbre_decay, loudness_db, sr=SR, dur=DUR):
    """Additive-synthesis waveform for one note. Returns float32 array of length sr*dur."""
    n = int(sr * dur)
    t = np.arange(n) / sr
    f0 = midi_to_hz(pitch_midi)

    # Sum harmonics up to Nyquist, amplitude decaying with harmonic index.
    wave = np.zeros(n, dtype=np.float64)
    k = 1
    while k * f0 < sr / 2:
        amp = np.exp(-timbre_decay * (k - 1))
        wave += amp * np.sin(2 * np.pi * k * f0 * t)
        k += 1

    # Normalize to unit peak, then apply a smooth attack/release to avoid clicks.
    wave /= np.abs(wave).max() + 1e-12
    env = np.ones(n)
    ramp = int(0.01 * sr)
    env[:ramp] = np.linspace(0, 1, ramp)
    env[-ramp:] = np.linspace(1, 0, ramp)
    wave *= env

    gain = 10.0 ** (loudness_db / 20.0)
    return (gain * wave).astype(np.float32)


def wave_to_mel(wave, sr=SR, n_mels=N_MELS):
    """Log-mel spectrogram in dB. Returns (n_mels, T) float32."""
    mel = librosa.feature.melspectrogram(
        y=wave, sr=sr, n_fft=N_FFT, hop_length=HOP, n_mels=n_mels, power=2.0
    )
    return librosa.power_to_db(mel, ref=1.0).astype(np.float32)


def z_to_mel(pitch_midi, timbre_decay, loudness_db):
    """Full mixing g: latents -> log-mel. Convenience wrapper."""
    return wave_to_mel(synthesize_note(pitch_midi, timbre_decay, loudness_db))
