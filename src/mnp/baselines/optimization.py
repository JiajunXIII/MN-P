"""Domain-balanced sampling and sharpness-aware training for W2V2-AASIST."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..data import Row

FAKE_WEIGHT = 5160 / 45598


def weighted_ce(logits: Tensor, labels: Tensor) -> Tensor:
    """Mean over rows, not the sum of observed class weights."""
    ce = F.cross_entropy(logits, labels.long(), reduction="none")
    weights = logits.new_tensor([1.0, FAKE_WEIGHT])
    return (ce * weights.index_select(0, labels.long())).mean()


def balanced_batches(rows: list[Row], seed: int, epoch: int) -> Iterator[list[int]]:
    """Use the historical domain order, including a full final batch with pool refill."""
    domains = ("codecfake", "asvspoof2019_la")
    labels = np.asarray([row.path.split("/", 1)[0] for row in rows])
    if epoch < 1 or set(labels) != set(domains):
        raise ValueError("CSAM requires both domains and a one-based epoch")
    indices = [np.flatnonzero(labels == domain) for domain in domains]
    rng = np.random.default_rng(seed + 1009 * epoch)
    pools = [rng.permutation(index) for index in indices]
    offsets = [0, 0]
    for _ in range((len(rows) + 7) // 8):
        batch = []
        for i in range(2):
            for _ in range(4):
                if offsets[i] == len(pools[i]):
                    pools[i] = rng.permutation(indices[i])
                    offsets[i] = 0
                batch.append(int(pools[i][offsets[i]]))
                offsets[i] += 1
        rng.shuffle(batch)
        yield batch


@contextmanager
def sam_perturbation(model: nn.Module, rho: float) -> Iterator[None]:
    """Perturb at fixed radius and suppress running-stat updates in the second pass."""
    parameters = [p for p in model.parameters() if p.grad is not None]
    if not parameters or rho <= 0:
        raise ValueError("SAM needs gradients and a positive radius")
    norm = torch.norm(torch.stack([p.grad.norm(p=2) for p in parameters]), p=2)
    if not torch.isfinite(norm):
        raise FloatingPointError("Non-finite first-pass gradients")
    scale = rho / (norm + 1e-12)
    saved = [p.detach().clone() for p in parameters]
    bn = [
        (m, m.momentum) for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)
    ]
    try:
        with torch.no_grad():
            for p in parameters:
                p.add_(p.grad * scale)
            for module, _ in bn:
                module.momentum = 0.0
        yield
    finally:
        with torch.no_grad():
            for p, old in zip(parameters, saved, strict=True):
                p.copy_(old)
            for module, momentum in bn:
                module.momentum = momentum
