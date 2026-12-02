"""InceptionTime-1D architecture for multi-scale ECG morphology cross-checking."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from .xresnet1d import AdaptiveConcatPool1d


class InceptionModule1d(nn.Module):
    """Multi-scale parallel 1D convolution block with bottleneck projection."""

    def __init__(
        self,
        in_channels: int,
        nb_filters: int = 32,
        kernel_sizes: Sequence[int] = (9, 19, 39),
        use_bottleneck: bool = True,
    ) -> None:
        super().__init__()
        bottleneck_ch = nb_filters if (use_bottleneck and in_channels > 1) else in_channels
        self.bottleneck = (
            nn.Conv1d(in_channels, bottleneck_ch, kernel_size=1, bias=False)
            if (use_bottleneck and in_channels > 1)
            else nn.Identity()
        )
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(
                    bottleneck_ch,
                    nb_filters,
                    kernel_size=k,
                    padding=(k - 1) // 2,
                    bias=False,
                )
                for k in kernel_sizes
            ]
        )
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
            nn.Conv1d(in_channels, nb_filters, kernel_size=1, bias=False),
        )
        out_ch = nb_filters * (len(kernel_sizes) + 1)
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.bottleneck(x)
        branches = [conv(z) for conv in self.convs] + [self.maxpool_conv(x)]
        return self.act(self.bn(torch.cat(branches, dim=1)))


class _Shortcut1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Inception1d(nn.Module):
    """6-block InceptionTime-1D with residual skips every 3 blocks and concat pooling head."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        fs: int = 100,
        nb_filters: int = 32,
        depth: int = 6,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        kernels = (19, 39, 79) if int(fs) >= 400 else (9, 19, 39)
        block_out_ch = nb_filters * (len(kernels) + 1)

        self.blocks = nn.ModuleList()
        self.shortcuts = nn.ModuleList()
        cur_ch = in_channels
        skip_in_ch = in_channels
        for i in range(depth):
            self.blocks.append(
                InceptionModule1d(
                    in_channels=cur_ch,
                    nb_filters=nb_filters,
                    kernel_sizes=kernels,
                    use_bottleneck=True,
                )
            )
            cur_ch = block_out_ch
            if (i + 1) % 3 == 0:
                self.shortcuts.append(_Shortcut1d(skip_in_ch, cur_ch))
                skip_in_ch = cur_ch

        self.act = nn.ReLU(inplace=True)
        self.head = nn.Sequential(
            AdaptiveConcatPool1d(),
            nn.BatchNorm1d(cur_ch * 2),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(cur_ch * 2, 128),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(128),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        cur = x
        sc_idx = 0
        for i, blk in enumerate(self.blocks):
            cur = blk(cur)
            if (i + 1) % 3 == 0:
                cur = self.act(cur + self.shortcuts[sc_idx](res))
                res = cur
                sc_idx += 1
        return self.head(cur)
