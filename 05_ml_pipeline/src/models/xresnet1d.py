"""Canonical 1D XResNet (ResNet-D stem + AvgPool+MaxPool head) for PTB-XL ECG classification."""

from __future__ import annotations

from typing import List, Sequence

import torch
import torch.nn as nn


def _conv1d_block(
    in_ch: int,
    out_ch: int,
    kernel_size: int,
    stride: int = 1,
    act: bool = True,
) -> nn.Sequential:
    padding = (kernel_size - 1) // 2
    layers: List[nn.Module] = [
        nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=padding, bias=False),
        nn.BatchNorm1d(out_ch),
    ]
    if act:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class ResBlock1d(nn.Module):
    """Basic 2-layer 1D residual block with ResNet-D AvgPool downsampling shortcut."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 5, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = _conv1d_block(in_ch, out_ch, kernel_size=kernel_size, stride=stride, act=True)
        self.conv2 = _conv1d_block(out_ch, out_ch, kernel_size=kernel_size, stride=1, act=False)
        self.act = nn.ReLU(inplace=True)

        shortcut_layers: List[nn.Module] = []
        if stride != 1:
            shortcut_layers.append(nn.AvgPool1d(kernel_size=2, stride=stride, ceil_mode=True))
        if in_ch != out_ch:
            shortcut_layers.append(_conv1d_block(in_ch, out_ch, kernel_size=1, stride=1, act=False))
        self.shortcut = nn.Sequential(*shortcut_layers) if shortcut_layers else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv2(self.conv1(x)) + self.shortcut(x)
        return self.act(out)


class AdaptiveConcatPool1d(nn.Module):
    """Concatenate global AdaptiveMaxPool1d and AdaptiveAvgPool1d (2x channels)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x.amax(dim=-1), x.mean(dim=-1)], dim=1)


class XResNet1d(nn.Module):
    """1D XResNet-18/34 where only the stem Conv1d ``in_channels`` adapts to 8 vs. 4 vs. 1 leads."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        layers: Sequence[int] = (2, 2, 2, 2),
        stem_kernel_size: int = 5,
        block_kernel_size: int = 5,
        channels: Sequence[int] = (64, 128, 256, 512),
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        c0 = channels[0]
        # 3-conv ResNet-D stem; only layer 0 depends on in_channels
        self.stem = nn.Sequential(
            _conv1d_block(in_channels, 32, kernel_size=stem_kernel_size, stride=2, act=True),
            _conv1d_block(32, 32, kernel_size=stem_kernel_size, stride=1, act=True),
            _conv1d_block(32, c0, kernel_size=stem_kernel_size, stride=1, act=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )

        stages: List[nn.Module] = []
        cur_ch = c0
        for stage_idx, (n_blocks, out_ch) in enumerate(zip(layers, channels)):
            for blk_idx in range(n_blocks):
                stride = 2 if (blk_idx == 0 and stage_idx > 0) else 1
                stages.append(
                    ResBlock1d(cur_ch, out_ch, kernel_size=block_kernel_size, stride=stride)
                )
                cur_ch = out_ch
        self.backbone = nn.Sequential(*stages)

        self.head = nn.Sequential(
            AdaptiveConcatPool1d(),
            nn.BatchNorm1d(cur_ch * 2),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(cur_ch * 2, cur_ch),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(cur_ch),
            nn.Dropout(p=dropout),
            nn.Linear(cur_ch, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.backbone(self.stem(x))
        return self.head(z)


def xresnet1d18(
    in_channels: int,
    num_classes: int,
    fs: int = 100,
    dropout: float = 0.5,
) -> XResNet1d:
    """Standard PTB-XL XResNet1d-18 scaled cleanly for 100 Hz or 500 Hz."""
    k = 15 if int(fs) >= 400 else 5
    return XResNet1d(
        in_channels=in_channels,
        num_classes=num_classes,
        layers=(2, 2, 2, 2),
        stem_kernel_size=k,
        block_kernel_size=k,
        dropout=dropout,
    )


def xresnet1d34(
    in_channels: int,
    num_classes: int,
    fs: int = 100,
    dropout: float = 0.5,
) -> XResNet1d:
    """Deeper XResNet1d-34 variant."""
    k = 15 if int(fs) >= 400 else 5
    return XResNet1d(
        in_channels=in_channels,
        num_classes=num_classes,
        layers=(3, 4, 6, 3),
        stem_kernel_size=k,
        block_kernel_size=k,
        dropout=dropout,
    )
