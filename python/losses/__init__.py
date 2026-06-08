"""Training-only auxiliary losses for the VITS fine-tune (never affect inference)."""
from .stft import MultiResolutionSTFTLoss, multi_resolution_stft_loss

__all__ = ["MultiResolutionSTFTLoss", "multi_resolution_stft_loss"]
