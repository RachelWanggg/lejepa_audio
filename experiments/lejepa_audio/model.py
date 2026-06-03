"""Audio encoder: log-mel spectrogram -> embedding.

Analog of lejepa_id.models.make_cnn_encoder (which took 3x64x64 pixels). Here the
input is a single-channel mel spectrogram (1, 128, 44) and the output dim defaults to
the number of latents (matched-dim, as in the Reacher experiment) so SIGReg's
isotropic-Gaussian target is attainable.
"""

import torch
import torch.nn as nn


def make_audio_encoder(embed_dim=3, device="cpu"):
    """Small CNN for (B, 1, 128, 44) mel spectrograms -> (B, embed_dim)."""
    return nn.Sequential(
        nn.Conv2d(1, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.GELU(),    # 128x44 -> 64x22
        nn.Conv2d(32, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.GELU(),   # -> 32x11
        nn.Conv2d(64, 128, 3, 2, 1), nn.BatchNorm2d(128), nn.GELU(), # -> 16x6
        nn.Conv2d(128, 128, 3, 2, 1), nn.BatchNorm2d(128), nn.GELU(),# -> 8x3
        nn.AdaptiveAvgPool2d(1), nn.Flatten(),                       # -> 128
        nn.Linear(128, 128), nn.BatchNorm1d(128), nn.GELU(),
        nn.Linear(128, embed_dim),
    ).to(device)
