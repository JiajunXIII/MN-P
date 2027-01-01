"""Frozen XLS-R views and the four Table 2 baseline heads."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..aasist import W2VAASISTBackend
from ..nes2net import Nes2NetClassifier
from ..protocol import BASELINE_SYSTEMS
from ..weights import Encoder

SYSTEMS = BASELINE_SYSTEMS
FAD, CSAM, SLS, NES = SYSTEMS


class AllLayers(Encoder):
    """Return the embedding and all 24 Transformer outputs from one frozen pass."""

    @torch.no_grad()
    def forward(self, waveforms: Tensor) -> tuple[Tensor, ...]:
        self.model.eval()
        output = self.model(waveforms, output_hidden_states=True)
        layers = output.hidden_states
        if len(layers) != 25 or layers[-1].shape[1:] != (199, 1024):
            raise ValueError("Expected 25 XLS-R states for a four-second input")
        return layers


def feature_views(states: tuple[Tensor, ...], systems: Sequence[str]) -> dict[str, Tensor]:
    """Reuse one tensor per system across seeds. State zero precedes the Transformer."""
    if len(states) != 25 or not systems or not set(systems).issubset(SYSTEMS):
        raise ValueError("Unknown baseline or invalid XLS-R stack")
    views = {}
    if FAD in systems:
        views[FAD] = torch.stack(states[:24], dim=1)
    if SLS in systems:
        views[SLS] = torch.stack(states[1:], dim=1)
    for name in (CSAM, NES):
        if name in systems:
            views[name] = states[5]
    return views


class Expert(nn.Module):
    """The FAD comparison uses ReLU, while the MN-P arm uses GELU."""

    def __init__(self, channels: int, width: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(channels, width), nn.ReLU(), nn.Linear(width, channels))

    def forward(self, tokens: Tensor) -> Tensor:
        return self.net(tokens)


class FADRouter(nn.Module):
    """Route each token to two of 96 experts using the final XLS-R state."""

    def __init__(
        self, channels: int = 1024, layers: int = 24, per_layer: int = 4, width: int = 128
    ) -> None:
        super().__init__()
        self.layers = layers
        self.per_layer = per_layer
        self.experts = nn.ModuleList(Expert(channels, width) for _ in range(layers * per_layer))
        self.gate = nn.Linear(channels, len(self.experts))

    def forward(self, hidden: Tensor, last: Tensor) -> Tensor:
        batch, layers, frames, channels = hidden.shape
        if layers != self.layers or last.shape != (batch, frames, channels):
            raise ValueError("FAD needs aligned source and gate tokens")
        tokens = hidden.transpose(0, 1).reshape(layers, -1, channels)
        gate = last.reshape(-1, channels)
        logits = self.gate(gate)
        if self.training:
            logits = logits + torch.randn_like(logits) * 1e-2
        values, indices = torch.topk(torch.softmax(logits, dim=-1), 2, dim=-1)
        weights = values / values.sum(-1, keepdim=True).clamp_min(1e-12)
        fused = torch.zeros_like(gate)
        # Unselected experts must have grad=None so AdamW leaves them untouched.
        for i, expert in enumerate(self.experts):
            positions, slots = torch.where(indices == i)
            if not positions.numel():
                continue
            features = expert(tokens[i // self.per_layer].index_select(0, positions))
            fused.index_add_(0, positions, features * weights[positions, slots, None])
        return fused.reshape(batch, frames, channels)


class SensitiveLayers(nn.Module):
    """Shared sigmoid layer weights without across-layer normalization."""

    def __init__(self) -> None:
        super().__init__()
        self.layer_gate = nn.Linear(1024, 1)
        self.first_bn = nn.BatchNorm2d(1)
        self.activation = nn.SELU(inplace=True)
        self.fc1 = nn.Linear((199 // 3) * (1024 // 3), 1024)
        self.output_layer = nn.Linear(1024, 2)
        nn.init.zeros_(self.output_layer.weight)
        nn.init.zeros_(self.output_layer.bias)

    def forward(self, states: Tensor) -> Tensor:
        if states.shape[1:] != (24, 199, 1024):
            raise ValueError("SLS requires Transformer states 1 through 24")
        weights = torch.sigmoid(self.layer_gate(states.mean(dim=2)))
        pooled = torch.sum(states * weights.unsqueeze(-1), dim=1)
        features = self.activation(self.first_bn(pooled.unsqueeze(1)))
        x = F.max_pool2d(features, kernel_size=(3, 3)).flatten(1)
        logits = self.activation(self.output_layer(self.activation(self.fc1(x))))
        return F.log_softmax(logits, dim=1)


class Baseline(nn.Module):
    """Build one two-logit classifier in the original module initialization order."""

    def __init__(self, system: str) -> None:
        super().__init__()
        if system not in SYSTEMS:
            raise ValueError(f"Unknown Table 2 baseline: {system}")
        self.system = system
        if system == FAD:
            self.moef = FADRouter()
        if system == SLS:
            self.classifier = SensitiveLayers()
        elif system == NES:
            self.detector = Nes2NetClassifier(output_classes=2)
        else:
            self.detector = W2VAASISTBackend(output_dim=2)

    def forward(self, view: Tensor, last: Tensor) -> Tensor:
        if self.system == SLS:
            return self.classifier(view)
        if self.system == FAD:
            view = self.moef(view, last)
        if view.shape[1:] != (199, 1024):
            raise ValueError("The baseline backend requires 199 tokens with 1024 channels")
        return self.detector(view)


def fake_scores(logits: Tensor) -> np.ndarray:
    """Use the original CPU float32 softmax and class 1 for all four baselines."""
    if logits.ndim != 2 or logits.shape[1] != 2:
        raise ValueError("Expected two logits per utterance")
    batch = logits.detach().float().cpu()
    if not torch.isfinite(batch).all():
        raise ValueError("Non-finite baseline logits")
    return torch.softmax(batch, dim=1)[:, 1].numpy().astype(np.float64)
