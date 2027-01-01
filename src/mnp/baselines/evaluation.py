"""Paper-aligned waveform loading and shared-encoder Table 2 evaluation."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from ..data import BUCKETS, CU, PAPER_FILES, Row, load_manifest, read_audio, sha256
from ..evaluate import summarize
from ..metrics import evaluate
from ..run_info import record_environment, seed_process
from ..weights import XLSR_REVISION
from .checkpoint import Detector, load_detector
from .models import AllLayers, fake_scores, feature_views

LOG = logging.getLogger(__name__)


class Recordings(Dataset):
    """The comparison systems use the waveform only, never the residual matrix."""

    def __init__(self, root: Path, rows: list[Row]) -> None:
        self.root = root
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        row = self.rows[index]
        return torch.from_numpy(read_audio(self.root / row.path)), row.label


def test_subset(rows: list[Row], smoke: bool) -> list[Row]:
    selected = [r for r in rows if r.split == "test"]
    if not smoke:
        return selected
    return [
        next(r for r in selected if r.bucket == bucket and r.label == label)
        for bucket in BUCKETS
        for label in (0, 1)
    ]


def load_models(paths: list[Path], device: str, smoke: bool) -> dict[str, Detector]:
    result = {}
    for path in paths:
        detector = load_detector(path, smoke=smoke)
        name = f"{detector.model.system}-{detector.seed}"
        if name in result:
            raise ValueError(f"Duplicate baseline system and seed: {name}")
        detector.model.to(device)
        result[name] = detector
    if not result:
        raise ValueError("Specify at least one checkpoint")
    return result


@torch.inference_mode()
def predict(
    encoder: AllLayers, heads: dict[str, Detector], loader: DataLoader, device: str, quiet: bool
) -> dict[str, np.ndarray]:
    systems = tuple(detector.model.system for detector in heads.values())
    scores = {name: [] for name in heads}
    for wave, _ in tqdm(loader, desc="Table 2 baseline inference", mininterval=15, disable=quiet):
        states = encoder(wave.to(device, non_blocking=True))
        features = feature_views(states, systems)
        for key, detector in heads.items():
            logits = detector.model(features[detector.model.system], states[-1])
            scores[key].append(fake_scores(logits))
    return {key: np.concatenate(parts) for key, parts in scores.items()}


def score_predictions(
    rows: list[Row], heads: dict[str, Detector], scores: dict[str, np.ndarray], smoke: bool
) -> dict:
    """Score each run separately, retaining enough provenance for the table collector."""
    if not heads or heads.keys() != scores.keys():
        raise ValueError("Detector and score keys must match")
    if (
        not rows
        or len({r.id for r in rows}) != len(rows)
        or any(r.split != "test" or r.bucket not in BUCKETS for r in rows)
    ):
        raise ValueError("Expected unique Table 2 test rows with known buckets")
    labels = np.array([r.label for r in rows])
    cu = np.array([r.bucket == CU for r in rows])
    results = {}
    thresholds = {}
    for key, detector in heads.items():
        if detector.smoke and not smoke:
            raise ValueError("Cannot report formal metrics for diagnostic weights")
        system = detector.model.system
        group = thresholds.setdefault(system, {})
        if detector.seed in group:
            raise ValueError(f"Duplicate system and seed: {system} {detector.seed}")
        group[detector.seed] = detector.threshold
        values = scores[key]
        if values.shape != labels.shape or not np.all((0.0 <= values) & (values <= 1.0)):
            raise ValueError(f"Missing or invalid score for {key}")
        if not smoke:
            metrics = evaluate(labels, values, cu, detector.threshold)
            results.setdefault(system, {})[detector.seed] = {k: 100 * v for k, v in metrics.items()}
    return {
        "table": 2,
        "unit": "percent",
        "manifest_sha256": PAPER_FILES["manifest.csv"],
        "cu_rows": int(cu.sum()),
        "fake_rows": int(labels.sum()),
        "cu_fake_rows": int(labels[cu].sum()),
        "dev_thresholds": thresholds,
        "smoke": smoke,
        "rows": len(rows),
        "per_seed_percent": results,
        "three_seed_mean_percent": summarize(results),
    }


def run_evaluation(args: argparse.Namespace) -> None:
    if args.output.exists():
        raise FileExistsError("Choose a new output folder")
    seed_process(3407, "high")
    rows = test_subset(load_manifest(args.manifest), args.smoke)
    heads = load_models(args.weights, args.device, args.smoke)
    config = {
        "manifest_sha256": PAPER_FILES["manifest.csv"],
        "xlsr_revision": XLSR_REVISION,
        "weights": {key: sha256(path) for key, path in zip(heads, args.weights, strict=True)},
        "dev_thresholds": {key: v.threshold for key, v in heads.items()},
        "smoke": args.smoke,
        "batch_size": 8,
        "workers": args.workers,
    }
    loader = DataLoader(
        Recordings(args.audio, rows),
        batch_size=8,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=args.device == "cuda",
    )
    encoder = AllLayers(args.xlsr).to(args.device).eval()
    args.output.mkdir(parents=True, exist_ok=False)
    record_environment(args.output, config, args.device)
    scores = predict(encoder, heads, loader, args.device, args.quiet)
    summary = score_predictions(rows, heads, scores, args.smoke)
    summary.update(
        device=args.device, batch_size=config["batch_size"], torch=str(torch.__version__)
    )
    np.savez_compressed(
        args.output / "predictions.npz",
        id=np.array([r.id for r in rows]),
        label=np.array([r.label for r in rows]),
        cu=np.array([r.bucket == CU for r in rows]),
        **scores,
    )
    text = json.dumps(summary, indent=2, allow_nan=False)
    (args.output / "metrics.json").write_text(text + "\n", encoding="utf8")
    LOG.info("%s", text)
