"""Evaluate newly trained Table 3 checkpoints and average rates over seeds."""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..data import CU
from ..evaluate import summarize
from ..metrics import evaluate as metrics
from ..separation import ResidualSeparator
from ..weights import Encoder
from .batches import Batches, residual_kind, select_stats
from .splits import SmallInputs, subset
from .states import Detector, load_best

LOG = logging.getLogger(__name__)


def population(outputs: dict[int, dict[str, np.ndarray]]) -> dict[str, dict[int, int]]:
    """Record the actual test and codec-unseen denominators used in this run."""
    return {
        "rows_per_seed": {k: len(v["label"]) for k, v in outputs.items()},
        "cu_rows_per_seed": {k: int(v["cu"].sum()) for k, v in outputs.items()},
        "fake_rows_per_seed": {k: int(v["label"].sum()) for k, v in outputs.items()},
        "cu_fake_rows_per_seed": {k: int(v["label"][v["cu"]].sum()) for k, v in outputs.items()},
    }


def validate_inputs(inputs: SmallInputs, detector: Detector) -> None:
    if detector.cfg.system != "mn-p":
        return
    expected = select_stats(inputs, detector.cfg.smoke)
    if (
        expected is None
        or detector.stats is None
        or detector.cfg.b2_hash != inputs.feature_hash
        or any(not np.array_equal(a, b) for a, b in zip(expected, detector.stats, strict=True))
    ):
        raise ValueError("MN-P requires the same feature file and training statistics")


@torch.inference_mode()
def predict(
    batches: Batches, detectors: dict[str, Detector], encoder: Encoder, smoke: bool
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, float]]]:
    inputs = batches.inputs
    idxs = subset(inputs.rows, "test", smoke)
    targets = np.array([inputs.rows[i].label for i in idxs])
    cu = np.array([inputs.rows[i].bucket == CU for i in idxs])
    ids = np.array([inputs.rows[i].id for i in idxs])
    arrays = {"id": ids, "label": targets, "cu": cu}
    scores = {k: [] for k in detectors}
    for d in detectors.values():
        validate_inputs(inputs, d)
        d.head.to(batches.device).eval()
    batch_size = next(iter(detectors.values())).cfg.batch_size
    loader = DataLoader(idxs, batch_size=batch_size, shuffle=False)
    for idx in tqdm(loader, desc="Table 3 test", mininterval=10):
        wave, residual, _ = batches.read(idx, "mn-s" in detectors)
        layers = encoder(wave)
        for system, d in detectors.items():
            aux = residual if system == "mn-s" else batches.pooled(idx, d.stats)
            logits = d.head(layers, aux).float().cpu()
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Non-finite detector logits")
            scores[system].append(torch.sigmoid(logits).numpy())
    rates = {}
    for system, d in detectors.items():
        arrays[system] = np.concatenate(scores[system])
        arrays[system + "_threshold"] = np.array(d.threshold)
        if not smoke:
            result = metrics(targets, arrays[system], cu, d.threshold)
            rates[system] = {key: 100 * value for key, value in result.items()}
    return arrays, rates


def evaluate(args: argparse.Namespace) -> None:
    if args.output.exists():
        raise FileExistsError("Choose a new output directory")
    models: dict[int, dict[str, Detector]] = defaultdict(dict)
    for path in args.weights:
        detector = load_best(path, args.smoke)
        seed, system = detector.cfg.seed, detector.cfg.system
        if system in models[seed]:
            raise ValueError(f"Duplicate {system} checkpoint for seed {seed}")
        models[seed][system] = detector
    residual = residual_kind(args, any("mn-s" in group for group in models.values()))
    for detectors in models.values():
        if "mn-s" in detectors and detectors["mn-s"].cfg.residual != residual:
            raise ValueError("Use the same MN-S residual source as during training")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    encoder = Encoder(args.xlsr).to(args.device).eval()
    separator = ResidualSeparator(args.demucs) if args.demucs else None
    outputs = {}
    rates = defaultdict(dict)
    for seed, detectors in sorted(models.items()):
        inputs = SmallInputs.load(args.inputs, seed, "mn-p" in detectors)
        batches = Batches(inputs, args.audio, args.device, args.no_vocals, separator)
        arrays, details = predict(batches, detectors, encoder, args.smoke)
        outputs[seed] = arrays
        for system, values in details.items():
            rates[system][seed] = values
    report = {
        "table": 3,
        "unit": "percent",
        **population(outputs),
        "smoke": args.smoke,
        "device": args.device,
        "residual": residual,
        "per_seed_percent": rates,
        "three_seed_mean_percent": summarize(rates),
        "models": {
            k: {name: d.cfg.identity() for name, d in group.items()} for k, group in models.items()
        },
        "dev_thresholds": {
            k: {name: d.threshold for name, d in group.items()} for k, group in models.items()
        },
    }
    args.output.mkdir(parents=True, exist_ok=False)
    for seed, arrays in outputs.items():
        np.savez_compressed(args.output / f"predictions-{seed}.npz", **arrays)
    text = json.dumps(report, indent=2, allow_nan=False)
    (args.output / "metrics.json").write_text(text + "\n", encoding="utf8")
    LOG.info("%s", json.dumps({k: v for k, v in report.items() if k != "models"}, indent=2))
