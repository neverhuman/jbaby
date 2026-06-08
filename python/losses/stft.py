"""Multi-resolution STFT auxiliary loss (Parallel WaveGAN, arXiv:1910.11480).

Sum over resolutions of (spectral-convergence + log-magnitude L1) between target and generated
waveform magnitudes. Parameter-free (so it adds zero state-dict keys) and training-only. Kept well
below the dominant mel L1 (``c_mel=45``) via the caller's ``--c-stft`` weight so it sharpens detail
without fighting the mel reconstruction.

Implemented as a plain object (NOT an ``nn.Module``) so it can never register submodules/buffers and
therefore never leaks into a saved checkpoint.
"""
from __future__ import annotations

import torch

DEFAULT_RESOLUTIONS = ((512, 128, 512), (1024, 256, 1024), (2048, 512, 2048))


def _stft_mag(x: torch.Tensor, n_fft: int, hop: int, win: int) -> torch.Tensor:
    """Magnitude STFT of a [B, T] waveform → [B, F, frames]."""
    window = torch.hann_window(win, device=x.device, dtype=x.dtype)
    spec = torch.stft(
        x, n_fft, hop_length=hop, win_length=win, window=window,
        center=True, pad_mode="reflect", normalized=False, onesided=True,
        return_complex=True,
    )
    return torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-7)


def multi_resolution_stft_loss(y: torch.Tensor, y_hat: torch.Tensor,
                               resolutions=DEFAULT_RESOLUTIONS) -> torch.Tensor:
    """y, y_hat: [B, T] float waveforms in [-1, 1]. Returns a scalar loss."""
    if y.dim() == 3:
        y = y.squeeze(1)
    if y_hat.dim() == 3:
        y_hat = y_hat.squeeze(1)
    total = y.new_zeros(())
    for (n_fft, hop, win) in resolutions:
        s_y = _stft_mag(y, n_fft, hop, win)
        s_g = _stft_mag(y_hat, n_fft, hop, win)
        # spectral convergence (Frobenius), per the PWG formulation
        sc = torch.norm(s_y - s_g, p="fro") / (torch.norm(s_y, p="fro") + 1e-7)
        # log-magnitude L1
        mag = torch.nn.functional.l1_loss(torch.log(s_g + 1e-7), torch.log(s_y + 1e-7))
        total = total + sc + mag
    return total / len(resolutions)


class MultiResolutionSTFTLoss:
    """Callable wrapper holding the resolution set (a plain object, not nn.Module)."""

    def __init__(self, resolutions=DEFAULT_RESOLUTIONS):
        self.resolutions = resolutions

    def __call__(self, y: torch.Tensor, y_hat: torch.Tensor) -> torch.Tensor:
        return multi_resolution_stft_loss(y, y_hat, self.resolutions)
