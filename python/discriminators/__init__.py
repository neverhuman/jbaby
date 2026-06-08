"""Training-only frontier discriminators for the VITS fine-tune.

These augment the vendored HiFi-GAN MPD+MSD ensemble during training to sharpen the generator's
output. They are **never exported** (only `model_g` is serialized to ONNX), so they add zero
inference cost / size. Each ensemble's ``forward(y, y_hat)`` returns the same
``(y_d_rs, y_d_gs, fmap_rs, fmap_gs)`` 4-tuple of lists as
``piper_train.vits.models.MultiPeriodDiscriminator``, so the vendored list-generic
``generator_loss`` / ``feature_loss`` / ``discriminator_loss`` consume them with no adapters.
"""
from .mrd import MultiResolutionDiscriminator
from .msstft import MultiScaleSTFTDiscriminator

__all__ = ["MultiResolutionDiscriminator", "MultiScaleSTFTDiscriminator"]
