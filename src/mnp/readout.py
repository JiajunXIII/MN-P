"""Table 1 linear heads, train-only transforms and balanced CSAM batches."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

from .run_info import seed_process

Transform = tuple[np.ndarray, np.ndarray, np.ndarray]


@dataclass(frozen=True)
class LinearConfig:
    seed: int = 3407
    batch_size: int = 4096
    epochs: int = 30
    patience: int = 5
    lr: float = 1e-3
    weight_decay: float = 1e-4
    tolerance: float = 1e-8


@dataclass(frozen=True)
class Fitted:
    weight: Tensor
    bias: Tensor
    best_epoch: int
    history: list[dict[str, float | int]]


def fit_transform(matrix: np.ndarray, train: np.ndarray) -> tuple[Transform, np.ndarray]:
    """Fit one shared transform on all binary training examples, including real speech."""
    if matrix.ndim != 2 or matrix.dtype != np.float32 or len(train) == 0:
        raise ValueError("Expected a float32 matrix and nonempty training rows")
    if np.isinf(matrix).any():
        raise ValueError("Infinite input features")
    values = matrix[train]
    if np.isnan(values).any():
        fill = np.nanmedian(values, axis=0)
        fill = np.nan_to_num(fill, nan=0.0).astype(np.float32)
        values = np.where(np.isnan(values), fill, values)
    else:
        fill = np.zeros(matrix.shape[1], dtype=np.float32)
    mean = values.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = values.std(axis=0, dtype=np.float64).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    result = np.where(np.isnan(matrix), fill, matrix)
    result -= mean
    result /= std
    if not np.isfinite(result).all():
        raise ValueError("Invalid normalized features")
    return (fill, mean, std), result


def _cycle(
    ids: np.ndarray, pool: np.ndarray, start: int, n: int, rng: np.random.Generator
) -> tuple[list[int], np.ndarray, int]:
    batch = []
    while n:
        if start >= len(pool):
            pool = rng.permutation(ids)
            start = 0
        take = min(n, len(pool) - start)
        batch.extend(pool[start : start + take].tolist())
        start += take
        n -= take
    return batch, pool, start


def balanced_batches(groups: np.ndarray, batch_size: int, seed: int) -> Iterator[np.ndarray]:
    """Cycle each exhausted class independently and emit a full final batch."""
    if groups.ndim != 1 or not len(groups):
        raise ValueError("Invalid CSAM groups")
    labels = np.unique(groups)
    if batch_size < len(labels):
        raise ValueError("Batch is smaller than number of sampling groups")
    rng = np.random.default_rng(seed)
    ids = [np.flatnonzero(groups == label) for label in labels]
    pools = [rng.permutation(x) for x in ids]
    offsets = [0] * len(labels)
    size, extra = divmod(batch_size, len(labels))
    for _ in range((len(groups) + batch_size - 1) // batch_size):
        batch = []
        for k, items in enumerate(ids):
            subset, pools[k], offsets[k] = _cycle(
                items, pools[k], offsets[k], size + int(k < extra), rng
            )
            batch.extend(subset)
        rng.shuffle(batch)
        yield np.asarray(batch, dtype=np.int64)


def loss_for(labels: np.ndarray, outputs: int, device: str) -> nn.Module:
    """Weight by unresampled training counts in addition to balanced sampling."""
    counts = np.bincount(labels, minlength=max(2, outputs))
    if (counts == 0).any() or len(counts) != max(2, outputs):
        raise ValueError("Training labels must cover all expected classes")
    if outputs == 1:
        return nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([counts[0] / counts[1]], dtype=torch.float32, device=device)
        )
    freq = counts.astype(np.float32)
    weights = freq.sum() / (freq * outputs)
    return nn.CrossEntropyLoss(weight=torch.from_numpy(weights).to(device))


def _pass(
    model: nn.Linear,
    x: Tensor,
    y: Tensor,
    batches: Iterator[np.ndarray],
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer | None,
) -> float:
    """Index a full batch at once instead of collating thousands of one-row tensors."""
    model.train(optimizer is not None)
    total = 0.0
    count = 0
    device = model.weight.device
    with torch.set_grad_enabled(model.training):
        for ids in batches:
            idx = torch.from_numpy(ids)
            inputs = x.index_select(0, idx).to(device)
            labels = y.index_select(0, idx).to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            outputs = model(inputs)
            if model.out_features == 1:
                outputs = outputs.flatten()
                labels = labels.float()
            loss = loss_fn(outputs, labels)
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            total += loss.item() * len(ids)
            count += len(ids)
    if not count or not np.isfinite(total):
        raise ValueError("Empty or non-finite readout epoch")
    return total / count


def train_linear(
    matrix: np.ndarray,
    labels: np.ndarray,
    train: np.ndarray,
    dev: np.ndarray,
    groups: np.ndarray,
    outputs: int,
    cfg: LinearConfig,
    device: str,
) -> Fitted:
    """Reset RNG for each head, minimize dev loss and restore the best epoch."""
    if len(groups) != len(train) or len(matrix) != len(labels):
        raise ValueError("Group indices must be local to the training subset")
    if np.intersect1d(train, dev).size:
        raise ValueError("Training and development examples overlap")
    seed_process(cfg.seed)
    model = nn.Linear(matrix.shape[1], outputs).to(device)
    criterion = loss_for(labels[train], outputs, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    x = torch.from_numpy(matrix)
    y = torch.from_numpy(labels.astype(np.int64, copy=False))
    best = None
    best_loss = float("inf")
    history = []
    for epoch in range(1, cfg.epochs + 1):
        order = balanced_batches(groups, cfg.batch_size, cfg.seed + epoch - 1)
        batches = (train[positions] for positions in order)
        validation = (dev[i : i + cfg.batch_size] for i in range(0, len(dev), cfg.batch_size))
        train_loss = _pass(model, x, y, batches, criterion, optimizer)
        dev_loss = _pass(model, x, y, validation, criterion, None)
        history.append({"epoch": epoch, "train_loss": train_loss, "dev_loss": dev_loss})
        if dev_loss < best_loss - cfg.tolerance:
            best_loss = dev_loss
            best = (model.weight.detach().cpu().clone(), model.bias.detach().cpu().clone(), epoch)
        if best and epoch - best[2] >= cfg.patience:
            break
    if best is None:
        raise ValueError("No valid readout epoch")
    return Fitted(*best, history)
