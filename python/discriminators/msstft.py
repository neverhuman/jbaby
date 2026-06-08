"""Multi-Scale complex-STFT Discriminator — EnCodec / DAC style (the CQT substitute).

Looks at the **complex** STFT (real+imag as 2 input channels) at three scales, so it is *phase
aware* — complementary to the magnitude-only MRD. We deliberately use complex-STFT rather than a
constant-Q (CQT) discriminator: a CQT's low-frequency bins need an analysis window of
``Q·fs/f_k`` samples, which exceeds our 8192-sample (~0.5 s @ 16 kHz) training slice for the bottom
octaves, leaving them undefined. Complex-STFT has no such minimum-window pathology and needs no extra
dependency. Same freq-strided (stride=(2,1)) short-slice adaptation as the MRD.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import weight_norm

DEFAULT_RESOLUTIONS = ((512, 128, 512), (1024, 256, 1024), (2048, 512, 2048))


def stft_complex(x: torch.Tensor, n_fft: int, hop: int, win: int) -> torch.Tensor:
    """Complex STFT of a [B, T] (or [B, 1, T]) waveform → [B, 2, F, frames] (real, imag)."""
    if x.dim() == 3:
        x = x.squeeze(1)
    window = torch.hann_window(win, device=x.device, dtype=x.dtype)
    spec = torch.stft(
        x, n_fft, hop_length=hop, win_length=win, window=window,
        center=True, pad_mode="reflect", normalized=False, onesided=True,
        return_complex=True,
    )
    return torch.stack([spec.real, spec.imag], dim=1)  # [B, 2, F, frames]


class DiscriminatorSTFT(nn.Module):
    """One scale: 2D conv stack over the 2-channel complex spectrogram (freq-strided)."""

    def __init__(self, resolution):
        super().__init__()
        self.n_fft, self.hop, self.win = resolution
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv2d(2, 32, (3, 9), padding=(1, 4))),
            weight_norm(nn.Conv2d(32, 32, (3, 9), stride=(2, 1), padding=(1, 4))),
            weight_norm(nn.Conv2d(32, 32, (3, 9), stride=(2, 1), padding=(1, 4))),
            weight_norm(nn.Conv2d(32, 32, (3, 9), stride=(2, 1), padding=(1, 4))),
            weight_norm(nn.Conv2d(32, 32, (3, 3), padding=(1, 1))),
        ])
        self.conv_post = weight_norm(nn.Conv2d(32, 1, (3, 3), padding=(1, 1)))

    def forward(self, x):
        spec = stft_complex(x, self.n_fft, self.hop, self.win)  # [B,2,F,T]
        fmap = []
        for layer in self.convs:
            spec = F.leaky_relu(layer(spec), 0.1)
            fmap.append(spec)
        spec = self.conv_post(spec)
        fmap.append(spec)
        return torch.flatten(spec, 1, -1), fmap


class MultiScaleSTFTDiscriminator(nn.Module):
    def __init__(self, resolutions=DEFAULT_RESOLUTIONS):
        super().__init__()
        self.discriminators = nn.ModuleList([DiscriminatorSTFT(r) for r in resolutions])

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
