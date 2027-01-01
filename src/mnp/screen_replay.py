"""Recompute Table 1 from binary scores and aggregate source-probe confusion counts."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from .metrics import operating_point

CANDIDATES = (
    "B1",
    "B2-CB",
    "B2-NV",
    "B2-XV",
    "B2-V",
    "B3",
    "B4",
    "B4-NV",
    "B4-XV",
    "B4-V",
    "B5",
    "B6",
)


def confusion_f1(counts: np.ndarray) -> float:
    """Macro F1 over the union of classes seen in targets and predictions."""
    if (
        counts.ndim != 2
        or counts.shape[0] != counts.shape[1]
        or counts.dtype.kind not in "iu"
        or (counts < 0).any()
        or not counts.any()
    ):
        raise ValueError("Expected a nonempty square confusion matrix of nonnegative counts")
    support = counts.sum(0) + counts.sum(1)
    active = support > 0
    return float(np.mean(2.0 * np.diag(counts)[active] / support[active]))


def calculate(
    labels: np.ndarray, cu: np.ndarray, scores: np.ndarray, confusion: np.ndarray
) -> tuple[float, float, float]:
    if (
        scores.shape != labels.shape
        or scores.dtype.kind != "f"
        or not np.all((0 <= scores) & (scores <= 1))
    ):
        raise ValueError("Expected one finite binary score in [0,1] per test item")
    if confusion.shape != (12, 12) or not np.array_equal(
        confusion.sum(1), [0, 0, 0, 4914, 0, 4905, 4444, 4444, 4445, 4444, 4443, 4447]
    ):
        raise ValueError("Source-probe confusion matrix does not match the screening protocol")
    return (
        operating_point(labels, scores)[1],
        operating_point(labels[cu], scores[cu])[1],
        confusion_f1(confusion),
    )


def replay(path: Path) -> list[tuple[str, float, float, float]]:
    with np.load(path, allow_pickle=False) as archive:
        expected = {"label", "cu"} | {
            f"{c}_{k}" for c in CANDIDATES for k in ("scores", "confusion")
        }
        if set(archive.files) != expected or len(archive.files) != len(expected):
            raise ValueError("Incomplete or unexpected Table 1 score arrays")
        label, cu = archive["label"], archive["cu"]
        if (
            label.shape != (190845,)
            or label.sum() != 143523
            or cu.dtype != np.bool_
            or cu.shape != label.shape
            or cu.sum() != 48603
            or label[cu].sum() != 44159
        ):
            raise ValueError("Unexpected binary screening roster")
        results = []
        for code in CANDIDATES:
            values = calculate(label, cu, archive[f"{code}_scores"], archive[f"{code}_confusion"])
            results.append((code, *values))
    return sorted(results, key=lambda row: row[1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("candidate", "eer_percent", "cu_eer_percent", "source_f1"))
    for code, eer, cu, f1 in replay(args.archive):
        writer.writerow((code, f"{eer * 100:.3f}", f"{cu * 100:.3f}", f"{f1:.3f}"))


if __name__ == "__main__":
    main()
