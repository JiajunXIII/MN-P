"""Basic Nested Res2Net TDNN backend for matched MN-P and M0 experiments."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class SqueezeExcitation1d(nn.Module):
    def __init__(self, channels: int, ratio: int) -> None:
        super().__init__()
        if ratio <= 0 or channels % ratio != 0:
            raise ValueError("SE ratio must be positive and divide channels")
        self.layers = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(channels, channels // ratio, kernel_size=1),
            nn.ReLU(),
            nn.Conv1d(channels // ratio, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        return inputs * self.layers(inputs)


class Bottle2neck1d(nn.Module):
    def __init__(
        self,
        channels: int,
        *,
        kernel_size: int,
        dilation: int,
        scale: int,
        se_ratio: int,
    ) -> None:
        super().__init__()
        if channels % scale != 0:
            raise ValueError("Bottle2neck channels must be divisible by scale")
        width = channels // scale
        self.width = width
        self.num_branches = scale - 1
        self.conv1 = nn.Conv1d(channels, width * scale, kernel_size=1)
        self.bn1 = nn.BatchNorm1d(width * scale)
        padding = math.floor(kernel_size / 2) * dilation
        self.convs = nn.ModuleList(
            nn.Conv1d(width, width, kernel_size, dilation=dilation, padding=padding)
            for _ in range(self.num_branches)
        )
        self.bns = nn.ModuleList(nn.BatchNorm1d(width) for _ in range(self.num_branches))
        self.conv3 = nn.Conv1d(width * scale, channels, kernel_size=1)
        self.bn3 = nn.BatchNorm1d(channels)
        self.activation = nn.ReLU()
        self.se = SqueezeExcitation1d(channels, se_ratio)

    def forward(self, inputs: Tensor) -> Tensor:
        residual = inputs
        projected = self.bn1(self.activation(self.conv1(inputs)))
        splits = torch.split(projected, self.width, dim=1)
        outputs: list[Tensor] = []
        branch: Tensor | None = None
        for index in range(self.num_branches):
            branch = splits[index] if branch is None else branch + splits[index]
            branch = self.bns[index](self.activation(self.convs[index](branch)))
            outputs.append(branch)
        outputs.append(splits[self.num_branches])
        merged = self.bn3(self.activation(self.conv3(torch.cat(outputs, dim=1))))
        return self.se(merged) + residual


class NestedRes2NetTDNN(nn.Module):
    """Basic 8x8 nested Res2Net backend with temporal mean pooling."""

    def __init__(
        self,
        *,
        input_channels: int = 1_024,
        outer_scale: int = 8,
        inner_scale: int = 8,
        dilation: int = 1,
        se_ratio: int = 1,
    ) -> None:
        super().__init__()
        if input_channels % outer_scale != 0:
            raise ValueError("input channels must be divisible by outer scale")
        self.input_channels = int(input_channels)
        self.outer_scale = int(outer_scale)
        self.inner_scale = int(inner_scale)
        self.dilation = int(dilation)
        self.se_ratio = int(se_ratio)
        self.outer_width = self.input_channels // self.outer_scale
        self.blocks = nn.ModuleList(
            Bottle2neck1d(
                self.outer_width,
                kernel_size=3,
                dilation=self.dilation,
                scale=self.inner_scale,
                se_ratio=self.se_ratio,
            )
            for _ in range(self.outer_scale - 1)
        )
        self.branch_bns = nn.ModuleList(
            nn.BatchNorm1d(self.outer_width) for _ in range(self.outer_scale - 1)
        )
        self.output_bn = nn.BatchNorm1d(self.input_channels)
        self.activation = nn.ReLU()

    def forward(self, inputs: Tensor) -> Tensor:
        if inputs.ndim != 3 or inputs.shape[1] != self.input_channels:
            raise ValueError(
                f"Nes2Net expects [batch,{self.input_channels},time], got {tuple(inputs.shape)}"
            )
        splits = torch.split(inputs, self.outer_width, dim=1)
        outputs: list[Tensor] = []
        branch: Tensor | None = None
        for index, block in enumerate(self.blocks):
            branch = splits[index] if branch is None else branch + splits[index]
            branch = self.branch_bns[index](self.activation(block(branch)))
            outputs.append(branch)
        outputs.append(splits[-1])
        merged = self.activation(self.output_bn(torch.cat(outputs, dim=1)))
        return torch.mean(merged, dim=-1)


class Nes2NetClassifier(nn.Module):
    """Nested Res2Net embedding followed by the binary head."""

    def __init__(
        self,
        *,
        input_dim: int = 1_024,
        outer_scale: int = 8,
        inner_scale: int = 8,
        dilation: int = 1,
        se_ratio: int = 1,
        output_classes: int = 1,
    ) -> None:
        super().__init__()
        self.backend = NestedRes2NetTDNN(
            input_channels=input_dim,
            outer_scale=outer_scale,
            inner_scale=inner_scale,
            dilation=dilation,
            se_ratio=se_ratio,
        )
        self.output_layer = nn.Linear(input_dim, output_classes)

    def forward(self, sequence: Tensor) -> Tensor:
        embedding = self.backend(sequence.transpose(1, 2))
        return self.output_layer(embedding)
