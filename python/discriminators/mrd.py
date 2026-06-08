"""Multi-Resolution (magnitude-STFT) Discriminator — UnivNet / BigVGAN style.

Three sub-discriminators look at the STFT *magnitude* at different resolutions; together they catch
spectral detail that the time-domain MPD/MSD miss. **Short-slice adaptation:** the VITS training
segment is 8192 samples (~0.5 s at 16 kHz), so the STFT has only ~17-65 time frames. We therefore
stride along the **frequency** axis (stride=(2,1)) and **preserve** the time axis — the canonical
UnivNet stride=(1,2) would crush the coarse-resolution time axis to a few frames.

Reused by `python/losses/stft.py` indirectly via the same resolution set. Output interface matches
`MultiPeriodDiscriminator` so the vendored GAN losses drop in.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import weight_norm

# (n_fft, hop, win). Frame count at 8192 samples ≈ 1 + 8192/hop → ~65 / ~33 / ~17.
DEFAULT_RESOLUTIONS = ((512, 128, 512), (1024, 256, 1024), (2048, 512, 2048))


def stft_magnitude(x: torch.Tensor, n_fft: int, hop: int, win: int) -> torch.Tensor:
    """Magnitude STFT of a [B, T] (or [B, 1, T]) waveform → [B, F, frames]."""
    if x.dim() == 3:
        x = x.squeeze(1)
    window = torch.hann_window(win, device=x.device, dtype=x.dtype)
    spec = torch.stft(
        x, n_fft, hop_length=hop, win_length=win, window=window,
        center=True, pad_mode="reflect", normalized=False, onesided=True,
        return_complex=True,
    )
    return torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-7)  # [B, F, frames]


class DiscriminatorR(nn.Module):
    """One resolution: 2D conv stack over the magnitude spectrogram (freq-strided)."""

    def __init__(self, resolution):
        super().__init__()
        self.n_fft, self.hop, self.win = resolution
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv2d(1, 32, (3, 9), padding=(1, 4))),
            weight_norm(nn.Conv2d(32, 32, (3, 9), stride=(2, 1), padding=(1, 4))),
            weight_norm(nn.Conv2d(32, 32, (3, 9), stride=(2, 1), padding=(1, 4))),
            weight_norm(nn.Conv2d(32, 32, (3, 9), stride=(2, 1), padding=(1, 4))),
            weight_norm(nn.Conv2d(32, 32, (3, 3), padding=(1, 1))),
        ])
        self.conv_post = weight_norm(nn.Conv2d(32, 1, (3, 3), padding=(1, 1)))

    def forward(self, x):
        mag = stft_magnitude(x, self.n_fft, self.hop, self.win).unsqueeze(1)  # [B,1,F,T]
        fmap = []
        for layer in self.convs:
            mag = F.leaky_relu(layer(mag), 0.1)
            fmap.append(mag)
        mag = self.conv_post(mag)
        fmap.append(mag)
        return torch.flatten(mag, 1, -1), fmap


class MultiResolutionDiscriminator(nn.Module):
    def __init__(self, resolutions=DEFAULT_RESOLUTIONS):
        super().__init__()
        self.discriminators = nn.ModuleList([DiscriminatorR(r) for r in resolutions])

    def forward(self, y, y_hat):
        y_d_rs, y_d_gs, fmap_rs, fmap_gs = [], [], [], []
        for d in self.discriminators:
            y_d_r, fmap_r = d(y)
            y_d_g, fmap_g = d(y_hat)
            y_d_rs.append(y_d_r)
            y_d_gs.append(y_d_g)
            fmap_rs.append(fmap_r)
            fmap_gs.append(fmap_g)
        return y_d_rs, y_d_gs, fmap_rs, fmap_gs
