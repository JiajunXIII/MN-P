"""Token-level mixture of experts and pooled residual fusion."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .aasist import W2VAASISTBackend
from .nes2net import Nes2NetClassifier
from .protocol import MAIN_SYSTEMS


def apply_topk_gate(weights: Tensor, top_k: int) -> Tensor:
    """Keep top-k expert weights and renormalize."""

    if top_k <= 0 or top_k >= weights.shape[1]:
        return weights
    _, indices = torch.topk(weights, k=top_k, dim=1)
    mask = torch.zeros_like(weights)
    mask.scatter_(1, indices, 1.0)
    masked = weights * mask
    return masked / torch.clamp(masked.sum(dim=1, keepdim=True), min=1e-12)


class TokenExpert(nn.Module):
    """Small token-level expert mapping 1024-D XLS-R tokens to 1024-D tokens."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, tokens: Tensor) -> Tensor:
        return self.net(tokens)


class TokenLevelMoEF(nn.Module):
    """Token-level MoEF over selected XLS-R sequence hidden-state sources."""

    def __init__(
        self,
        num_sources: int,
        input_dim: int,
        experts_per_source: int,
        expert_hidden_dim: int,
        top_k: int,
        noisy_gating: bool,
    ) -> None:
        super().__init__()
        self.num_sources = int(num_sources)
        self.input_dim = int(input_dim)
        self.experts_per_source = int(experts_per_source)
        self.num_experts = self.num_sources * self.experts_per_source
        self.top_k = int(top_k)
        self.noisy_gating = bool(noisy_gating)
        self.experts = nn.ModuleList(
            TokenExpert(self.input_dim, int(expert_hidden_dim), self.input_dim)
            for _ in range(self.num_experts)
        )
        self.gate = nn.Linear(self.input_dim, self.num_experts)

    def forward(self, hidden_states: Tensor, gate_source: Tensor) -> dict[str, Tensor]:
        if hidden_states.ndim != 4:
            raise ValueError(
                f"MoEF expects [batch,sources,time,dim], got {tuple(hidden_states.shape)}"
            )
        batch_size, num_sources, time_steps, dim = hidden_states.shape
        if int(num_sources) != self.num_sources or int(dim) != self.input_dim:
            raise ValueError(
                f"MoEF source/dim mismatch: got sources={num_sources}, dim={dim}, "
                f"expected sources={self.num_sources}, dim={self.input_dim}"
            )
        tokens_by_source = hidden_states.transpose(0, 1).reshape(
            num_sources, batch_size * time_steps, dim
        )
        gate_input = gate_source.reshape(batch_size * time_steps, dim)
        logits = self.gate(gate_input)
        if self.training and self.noisy_gating:
            logits = logits + torch.randn_like(logits) * 1e-2
        weights = apply_topk_gate(torch.softmax(logits, dim=-1), self.top_k)
        expert_outputs = []
        for source_index in range(self.num_sources):
            source_tokens = tokens_by_source[source_index]
            for expert_index in range(self.experts_per_source):
                offset = source_index * self.experts_per_source + expert_index
                expert_outputs.append(self.experts[offset](source_tokens))
        stacked = torch.stack(expert_outputs, dim=1)
        fused_tokens = torch.sum(stacked * weights.unsqueeze(-1), dim=1)
        fused_sequence = fused_tokens.reshape(batch_size, time_steps, dim)
        source_weights = weights.reshape(
            batch_size, time_steps, self.num_sources, self.experts_per_source
        ).sum(dim=-1)
        return {
            "fused_sequence": fused_sequence,
            "gate_input": gate_input,
            "expert_weights": weights,
            "source_weights": source_weights.mean(dim=1),
            "mean_expert_weights": weights.reshape(batch_size, time_steps, self.num_experts).mean(
                dim=1
            ),
        }


class B2FeatureEncoder(nn.Module):
    """Encode one B2 feature vector into an XLS-R-dimension view vector."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(input_dim), int(hidden_dim)),
            nn.GELU(),
            nn.LayerNorm(int(hidden_dim)),
            nn.Linear(int(hidden_dim), int(output_dim)),
        )

    def forward(self, features: Tensor) -> Tensor:
        if features.ndim != 2:
            raise ValueError(f"B2FeatureEncoder expects [batch,dim], got {tuple(features.shape)}")
        return self.net(features)


class CrossViewGate(nn.Module):
    """Route between XLS-R sequence evidence and B2 view evidence."""

    def __init__(self, input_dim: int, hidden_dim: int, top_k: int) -> None:
        super().__init__()
        self.top_k = int(top_k)
        self.net = nn.Sequential(
            nn.Linear(int(input_dim) * 2, int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), 2),
        )

    def forward(self, xlsr_sequence: Tensor, b2_view: Tensor) -> dict[str, Tensor]:
        if xlsr_sequence.ndim != 3:
            raise ValueError(
                f"CrossViewGate expects XLS-R sequence [batch,time,dim], got {tuple(xlsr_sequence.shape)}"
            )
        if b2_view.ndim not in (2, 3):
            raise ValueError(
                "CrossViewGate expects auxiliary view [batch,dim] or [batch,time,dim], "
                f"got {tuple(b2_view.shape)}"
            )
        if (
            b2_view.shape[0] != xlsr_sequence.shape[0]
            or b2_view.shape[-1] != xlsr_sequence.shape[-1]
        ):
            raise ValueError("CrossViewGate auxiliary batch/dimension must match XLS-R sequence")
        if b2_view.ndim == 3 and b2_view.shape[1] != xlsr_sequence.shape[1]:
            raise ValueError(
                "CrossViewGate sequence auxiliary time length must match XLS-R sequence"
            )
        xlsr_summary = xlsr_sequence.mean(dim=1)
        auxiliary_summary = b2_view if b2_view.ndim == 2 else b2_view.mean(dim=1)
        weights = torch.softmax(
            self.net(torch.cat([xlsr_summary, auxiliary_summary], dim=1)), dim=1
        )
        weights = apply_topk_gate(weights, self.top_k)
        b2_sequence = (
            b2_view.unsqueeze(1).expand(-1, xlsr_sequence.shape[1], -1)
            if b2_view.ndim == 2
            else b2_view
        )
        fused_sequence = (
            weights[:, 0].view(-1, 1, 1) * xlsr_sequence
            + weights[:, 1].view(-1, 1, 1) * b2_sequence
        )
        return {
            "fused_sequence": fused_sequence,
            "cross_view_weights": weights,
            "b2_sequence": b2_sequence,
        }


LAYERS = (1, 3, 5, 7, 9, 12, 15, 18, 21, 24)
SYSTEMS = MAIN_SYSTEMS


class Head(nn.Module):
    """The complete trainable part. All systems accept the same frozen XLS-R states."""

    def __init__(self, name: str) -> None:
        super().__init__()
        if name not in SYSTEMS:
            raise ValueError(f"Unsupported system {name!r}. Expected one of {SYSTEMS}")
        self.name = name
        self.uses_b2 = name.startswith("mn-p-")
        self.moef = TokenLevelMoEF(len(LAYERS), 1024, 4, 128, 2, True)
        if self.uses_b2:
            self.b2_encoder = B2FeatureEncoder(127, 256, 1024)
            self.cross_view_gate = CrossViewGate(1024, 128, 0)
        self.detector = W2VAASISTBackend() if name.endswith("-aasist") else Nes2NetClassifier()

    def forward(self, layers: Tensor, features: Tensor | None = None) -> Tensor:
        """Return one logit per utterance. A positive logit favors the fake class."""
        if layers.ndim != 4 or tuple(layers.shape[1:]) != (len(LAYERS), 199, 1024):
            raise ValueError("Expected XLS-R states with shape [B, 10, 199, 1024]")
        if self.uses_b2 and (features is None or features.shape != (len(layers), 127)):
            raise ValueError("MN-P requires one standardized 127-D vector per utterance")
        sequence = self.moef(layers, layers[:, -1])["fused_sequence"]
        if self.uses_b2:
            view = self.b2_encoder(features)
            sequence = self.cross_view_gate(sequence, view)["fused_sequence"]
        return self.detector(sequence).reshape(-1)
