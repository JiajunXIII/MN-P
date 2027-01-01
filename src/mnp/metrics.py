"""ROC metrics for the paper. Label 1 and higher scores both indicate fake."""

from __future__ import annotations

import numpy as np


def _binary(values: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1 or not array.size or array.dtype.kind not in "biuf":
        raise ValueError(f"{name} must be a nonempty numeric vector")
    if not np.all((array == 0) | (array == 1)):
        raise ValueError(f"{name} must contain only 0 and 1")
    return array.astype(bool, copy=False)


def _inputs(labels: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    positive = _binary(labels, "labels")
    scores = np.asarray(scores)
    if scores.shape != positive.shape or scores.dtype.kind not in "iuf":
        raise ValueError("scores must be a numeric vector aligned with labels")
    values = scores.astype(np.float64, copy=False)
    if not np.isfinite(values).all():
        raise ValueError("scores must be finite")
    return positive, values


def operating_point(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float, float]:
    """Return ROC AUC, empirical EER and its threshold, without interpolation.

    Tied scores move together. Among points closest to FNR = FPR, select the
    first one in descending threshold order, including the all-negative point.
    AUC and EER are fractions.
    """
    positive, values = _inputs(labels, scores)
    n_fake = int(positive.sum())
    n_real = len(positive) - n_fake
    if not n_fake or not n_real:
        raise ValueError("ROC metrics require both real and fake samples")

    order = np.argsort(-values, kind="stable")
    descending = values[order]
    ends = np.r_[np.flatnonzero(descending[:-1] != descending[1:]), len(order) - 1]
    hits = np.cumsum(positive[order])[ends]
    tpr = np.r_[0.0, hits / n_fake]
    fpr = np.r_[0.0, (ends + 1 - hits) / n_real]
    fnr = 1.0 - tpr
    auc = np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2.0)
    index = int(np.argmin(np.abs(fnr - fpr)))
    eer = (fnr[index] + fpr[index]) / 2.0
    threshold = descending[ends[index - 1]] if index else descending[0] + 1e-6
    return float(auc), float(eer), float(threshold)


def evaluate(
    labels: np.ndarray,
    scores: np.ndarray,
    cu: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """Score a test split and its codec-unseen subset at one dev threshold.

    All values are fractions. Each EER comes from its own test ROC. Both
    fake-miss rates use the supplied development threshold.
    """
    positive, values = _inputs(labels, scores)
    subset = _binary(cu, "cu")
    if subset.shape != positive.shape:
        raise ValueError("cu must be aligned with labels")
    cutoff = np.asarray(threshold)
    if cutoff.ndim or cutoff.dtype.kind not in "iuf" or not np.isfinite(cutoff):
        raise ValueError("threshold must be a finite scalar")
    auc, eer, _ = operating_point(positive, values)
    _, cu_eer, _ = operating_point(positive[subset], values[subset])
    misses = values < float(cutoff)
    return {
        "auc": auc,
        "eer": eer,
        "fake_miss": float(misses[positive].mean()),
        "cu_eer": cu_eer,
        "cu_fake_miss": float(misses[positive & subset].mean()),
    }
