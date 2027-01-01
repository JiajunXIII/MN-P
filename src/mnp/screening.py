"""Recompute representation screening (Table 1) from frozen features and linear heads."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from dataclasses import dataclass, fields
from pathlib import Path
from typing import TextIO

import numpy as np
import torch
from safetensors import safe_open
from torch import Tensor
from torch.nn.functional import linear

from .data import sha256
from .metrics import operating_point
from .protocol import RUNTIME_SHA256, SCREEN_COUNTS, SPACES
from .run_info import record_environment

FORMAT = "mn-p-screening-v1"
TOTAL_ROWS = 519_141
TEST_ROWS = 190_845
BATCH = 4096
TEST_SHA256 = "c7fe7b3d4300a3f1ec630726a259d9ce774f8eaec7e306656f028382152ca4f0"
CLASSES = tuple(f"{prefix}{k:02d}" for prefix in ("A", "F") for k in range(1, 7))


def closed_class(source: str) -> int:
    """Map the eight eligible test sources to training class IDs."""
    if source in CLASSES[6:]:
        return CLASSES.index(source)
    return {"A16": CLASSES.index("A04"), "A19": CLASSES.index("A06")}.get(source, -1)


def macro_f1(labels: np.ndarray, predicted: np.ndarray) -> float:
    """Include classes found in either the ground truth or the predictions."""
    if labels.shape != predicted.shape or labels.ndim != 1 or labels.size == 0:
        raise ValueError("Source F1 requires aligned, nonempty vectors")
    scores = []
    for code in np.union1d(labels, predicted):
        truth, selected = labels == code, predicted == code
        scores.append(2 * (truth & selected).sum() / (truth.sum() + selected.sum()))
    return float(np.mean(scores))


@dataclass(frozen=True)
class TestSet:
    rows: np.ndarray
    label: np.ndarray
    cu: np.ndarray
    source: np.ndarray

    def fingerprint(self) -> str:
        """Hash aligned row IDs, labels, codec-unseen mask and closed-set sources."""
        digest = hashlib.sha256(self.rows.astype("<i4", copy=False).tobytes())
        for column in (self.label, self.cu, self.source):
            digest.update(column.tobytes())
        return digest.hexdigest()

    def validate(self) -> None:
        """Reject the small detector test split or a changed screening protocol."""
        arrays = (self.rows, self.label, self.cu, self.source)
        if any(array.shape != (TEST_ROWS,) for array in arrays):
            raise ValueError("Screening requires the full 190,845-row test split")
        if self.rows.dtype != np.int32 or self.label.dtype != np.int8:
            raise ValueError("Invalid row ID or binary label type")
        if self.cu.dtype != np.bool_ or self.source.dtype != np.int8:
            raise ValueError("Invalid CU mask or source type")
        if self.rows.min() < 0 or self.rows.max() >= TOTAL_ROWS or (np.diff(self.rows) <= 0).any():
            raise ValueError("Expected strictly increasing runtime row IDs in the feature matrix")
        if not np.isin(self.label, [0, 1]).all() or self.label.sum() != 143_523:
            raise ValueError("Unexpected screening test labels")
        if self.cu.sum() != 48_603 or self.label[self.cu].sum() != 44_159:
            raise ValueError("Unexpected screening codec-unseen subset")
        eligible = self.source >= 0
        if (self.cu[eligible]).any() or (self.label[eligible] != 1).any():
            raise ValueError("Only closed-set fakes are eligible for Source F1")
        unique, counts = np.unique(self.source, return_counts=True)
        expected = {
            -1: 154359,
            3: 4914,
            5: 4905,
            6: 4444,
            7: 4444,
            8: 4445,
            9: 4444,
            10: 4443,
            11: 4447,
        }
        if dict(zip(unique, counts)) != expected:
            raise ValueError("Unexpected closed-set source assignments")
        if self.fingerprint() != TEST_SHA256:
            raise ValueError("Screening row identities differ from the paper test split")


@dataclass(frozen=True)
class Probe:
    """Train-only statistics, a single-logit detector and a 12-class source probe."""

    fill_values: Tensor
    mean: Tensor
    std: Tensor
    binary_weight: Tensor
    binary_bias: Tensor
    source_weight: Tensor
    source_bias: Tensor

    @torch.inference_mode()
    def _logits(
        self,
        matrix: np.ndarray,
        rows: np.ndarray,
        device: torch.device,
        weight: Tensor,
        bias: Tensor,
    ) -> Tensor:
        w, b = weight.to(device), bias.to(device)
        chunks = []
        for offset in range(0, len(rows), BATCH):
            values = matrix[rows[offset : offset + BATCH]]
            filled = np.where(np.isnan(values), self.fill_values.numpy(), values)
            normalized = (filled - self.mean.numpy()) / self.std.numpy()
            chunks.append(linear(torch.from_numpy(normalized).to(device), w, b).cpu())
        result = torch.cat(chunks)
        if not torch.isfinite(result).all():
            raise ValueError("Non-finite screening logits")
        return result

    def evaluate(
        self, matrix: np.ndarray, test: TestSet, device: torch.device
    ) -> tuple[float, float, float]:
        logits = self._logits(matrix, test.rows, device, self.binary_weight, self.binary_bias)
        scores = torch.sigmoid(logits.flatten()).numpy()
        _, eer, _ = operating_point(test.label, scores)
        _, cu_eer, _ = operating_point(test.label[test.cu], scores[test.cu])
        # Preserve the original fake-only batching before applying the closed-set mask.
        fake = test.label == 1
        source = test.source[fake]
        preds = self._logits(matrix, test.rows[fake], device, self.source_weight, self.source_bias)
        eligible = source >= 0
        f1 = macro_f1(source[eligible], preds.numpy().argmax(axis=1)[eligible])
        return eer, cu_eer, f1


def validate_probe(probe: Probe, dim: int) -> None:
    shapes = ((dim,), (dim,), (dim,), (1, dim), (1,), (12, dim), (12,))
    for field, shape in zip(fields(Probe), shapes, strict=True):
        value = getattr(probe, field.name)
        if value.shape != shape or value.dtype != torch.float32 or not torch.isfinite(value).all():
            raise ValueError(f"Invalid screening tensor {field.name}, expected finite fp32 {shape}")
    if (probe.std <= 0).any():
        raise ValueError("Expected a strictly positive std vector")


def feature_path(root: Path, name: str) -> Path:
    """Accept either a flat download, per-space subfolders, or the archive layout."""
    filename = f"{name}.npy"
    paths = [root / filename, root / name / filename, *root.glob(f"features_*/{name}/{filename}")]
    matches = [path for path in paths if path.is_file()]
    if not matches:
        raise FileNotFoundError(f"Missing {filename} under {root}")
    if len(matches) != 1:
        raise ValueError(f"Multiple matches for {filename}, ambiguous feature root")
    return matches[0]


def open_features(path: Path, dim: int, digest: str) -> np.ndarray:
    if sha256(path) != digest:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    values = np.load(path, allow_pickle=False, mmap_mode="r")
    if values.shape != (TOTAL_ROWS, dim) or values.dtype != np.float32:
        raise ValueError(f"Expected float32 matrix of shape {(TOTAL_ROWS, dim)}")
    return values


def screen(
    bundle: Path, features: Path, device: torch.device
) -> list[tuple[str, str, float, float, float]]:
    """Recompute all candidates and sort by pooled EER, as in the paper."""
    results = []
    with safe_open(str(bundle), framework="pt", device="cpu") as data:
        metadata = data.metadata() or {}
        if FORMAT not in metadata:
            raise ValueError("Invalid screening bundle version")
        digests = json.loads(metadata[FORMAT])
        if not isinstance(digests, dict) or set(digests) != {name for _, name, _ in SPACES}:
            raise ValueError("Expected exactly 12 feature digests")
        test = TestSet(
            **{f.name: data.get_tensor(f"test.{f.name}").numpy() for f in fields(TestSet)}
        )
        test.validate()
        for code, name, dim in SPACES:
            path = feature_path(features, name)
            matrix = open_features(path, dim, digests[name])
            probe = Probe(**{f.name: data.get_tensor(f"{name}.{f.name}") for f in fields(Probe)})
            validate_probe(probe, dim)
            results.append((code, name, *probe.evaluate(matrix, test, device)))
    return sorted(results, key=lambda row: row[2])


def report(stream: TextIO, rows: list[tuple[str, str, float, float, float]]) -> None:
    csv_out = csv.writer(stream, lineterminator="\n")
    csv_out.writerow(["candidate", "feature", "eer_percent", "cu_eer_percent", "source_f1"])
    for code, name, eer, cu, f1 in rows:
        csv_out.writerow([code, name, f"{100 * eer:.9f}", f"{100 * cu:.9f}", f"{f1:.9f}"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True, help="screening.safetensors")
    parser.add_argument("--features", type=Path, required=True, help="Root of the 12 .npy matrices")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument(
        "--output", type=Path, help="New result directory for table1.csv and run.json"
    )
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Choose a new output directory")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    torch.set_float32_matmul_precision("highest")
    results = screen(args.bundle, args.features, torch.device(args.device))
    report(sys.stdout, results)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        config = {
            "runtime": RUNTIME_SHA256,
            "smoke": False,
            "mode": "fixed_heads",
            "spaces": [c for c, _, _ in SPACES],
            "bundle_sha256": sha256(args.bundle),
            **SCREEN_COUNTS,
        }
        record_environment(args.output, config, args.device)
        with (args.output / "table1.csv").open("x", encoding="utf8", newline="") as stream:
            report(stream, results)


if __name__ == "__main__":
    main()
