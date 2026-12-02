"""Factory for constructing matched-capacity 1D-CNN architectures across channel counts."""

from __future__ import annotations

import torch.nn as nn

from .inception1d import Inception1d
from .xresnet1d import xresnet1d18, xresnet1d34


def build_model(
    arch: str,
    in_channels: int,
    num_classes: int,
    fs: int = 100,
    dropout: float = 0.5,
) -> nn.Module:
    """Instantiate a supported 1D ECG classifier with identical downstream capacity."""
    key = arch.strip().lower()
    if key == "xresnet1d18":
        return xresnet1d18(in_channels=in_channels, num_classes=num_classes, fs=fs, dropout=dropout)
    if key == "xresnet1d34":
        return xresnet1d34(in_channels=in_channels, num_classes=num_classes, fs=fs, dropout=dropout)
    if key == "inception1d":
        return Inception1d(in_channels=in_channels, num_classes=num_classes, fs=fs, dropout=dropout)
    raise ValueError(f"Unsupported architecture {arch!r}; expected xresnet1d18, xresnet1d34, inception1d")


def count_parameters(model: nn.Module) -> int:
    """Return total trainable parameter count."""
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))
