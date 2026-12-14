"""BiRAP-Net on frozen audiovisual or word-aligned features."""
from .model import BiRAPNet, Reader, LocalResidual

__all__ = ["BiRAPNet", "Reader", "LocalResidual"]
