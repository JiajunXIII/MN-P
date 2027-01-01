"""Shared-encoder checkpoint evaluation. Scores are kept separate for each seed."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import BUCKETS, CU, PAPER_FILES, SEEDS, AudioRows, Inputs, sha256
from .metrics import evaluate
from .run_info import record_environment, seed_process
from .weights import XLSR_REVISION, Detector, Encoder, load_head

LOG = logging.getLogger(__name__)


def select_test(inputs: Inputs, smoke: bool) -> np.ndarray:
    indices = inputs.select("test")
    if not smoke:
        return indices
    # Cover both labels in all four buckets without interpreting smoke metrics.
    return np.array(
        [
            next(
                i
                for i in indices
                if inputs.rows[i].bucket == bucket and inputs.rows[i].label == label
            )
            for bucket in BUCKETS
            for label in (0, 1)
        ]
    )


def load_detectors(
    paths: list[Path], inputs: Inputs, device: str, *, smoke: bool = False
) -> list[Detector]:
    detectors = []
    seen = set()
    for path in paths:
        model = load_head(path)
        key = (model.head.name, model.seed)
        if key in seen:
            raise ValueError(f"Duplicate system and seed: {key}")
        seen.add(key)
        if model.seed not in SEEDS:
            raise ValueError(f"Unknown seed: {model.seed}")
        model.validate_inputs(inputs, diagnostic=smoke)
        model.head.to(device)
        detectors.append(model)
    return detectors


def summarize(results: dict[str, dict[int, dict[str, float]]]) -> dict[str, dict[str, float]]:
    means = {}
    for system, records in results.items():
        if set(records) != set(SEEDS):
            continue
        means[system] = {
            col: float(np.mean([records[s][col] for s in SEEDS])) for col in records[SEEDS[0]]
        }
    return means


@torch.inference_mode()
def run(args: argparse.Namespace) -> None:
    if args.batch_size < 1 or args.workers < 0:
        raise ValueError("Use a positive batch size and a non-negative worker count")
    if args.output.exists():
        raise FileExistsError(f"Use a new output directory: {args.output}")
    seed_process(SEEDS[0], "high")
    inputs = Inputs.resolve(args.inputs, args.manifest, args.recomputed)
    index = select_test(inputs, args.smoke)
    dataset = AudioRows(inputs, index, args.audio)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=args.device == "cuda",
        shuffle=False,
    )
    detectors = load_detectors(args.weights, inputs, args.device, smoke=args.smoke)
    encoder = Encoder(args.xlsr).to(args.device).eval()
    scores = [[] for _ in detectors]
    LOG.info("Evaluating %d utterances with %d heads", len(dataset), len(detectors))
    for wave, raw, _ in tqdm(loader, desc="XLS-R batches", mininterval=20, disable=args.quiet):
        layers = encoder(wave.to(args.device, non_blocking=True))
        for detector, parts in zip(detectors, scores):
            parts.append(detector.scores(layers, raw))
    labels = np.array([r.label for r in dataset.rows])
    cu = np.array([r.bucket == CU for r in dataset.rows])
    args.output.mkdir(parents=True, exist_ok=False)
    provenance = {
        "manifest_sha256": PAPER_FILES["manifest.csv"],
        "xlsr_revision": XLSR_REVISION,
        "weights": {
            f"{d.head.name}-{d.seed}": sha256(p)
            for d, p in zip(detectors, args.weights, strict=True)
        },
        "dev_thresholds": {f"{d.head.name}-{d.seed}": d.threshold for d in detectors},
        "b2_sha256": inputs.feature_hash or None,
        "recomputed": args.recomputed,
        "batch_size": args.batch_size,
        "workers": args.workers,
        "smoke": args.smoke,
    }
    record_environment(args.output, provenance, args.device)
    arrays = {"id": np.array([r.id for r in dataset.rows]), "label": labels, "cu": cu}
    results = {}
    for detector, parts in zip(detectors, scores):
        system, seed = detector.head.name, detector.seed
        values = np.concatenate(parts)
        arrays[f"{system}-{seed}"] = values
        if not args.smoke:
            metrics = evaluate(labels, values, cu, detector.threshold)
            results.setdefault(system, {})[seed] = {k: 100 * v for k, v in metrics.items()}
    np.savez_compressed(args.output / "predictions.npz", **arrays)
    report = {
        **provenance,
        "table": 2,
        "unit": "percent",
        "fake_rows": int(labels.sum()),
        "cu_rows": int(cu.sum()),
        "cu_fake_rows": int(labels[cu].sum()),
        "rows": len(index),
        "device": args.device,
        "torch": str(torch.__version__),
        "per_seed_percent": results,
        "three_seed_mean_percent": summarize(results),
    }
    summary = json.dumps(report, indent=2, allow_nan=False)
    (args.output / "metrics.json").write_text(summary + "\n", encoding="utf-8")
    LOG.info("%s", summary)


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--inputs", type=Path, help="Folder with manifest.csv, b2.npy and inputs.json"
    )
    source.add_argument(
        "--manifest", type=Path, help="Table 2 manifest alone for M0-only evaluation"
    )
    parser.add_argument(
        "--audio", type=Path, required=True, help="Root of the fixed 4 s, 16 kHz WAV tree"
    )
    parser.add_argument(
        "--weights",
        type=Path,
        nargs="+",
        required=True,
        help="One or more detector .safetensors paths",
    )
    parser.add_argument("--xlsr", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Eight diagnostic waveforms only, no performance results",
    )
    parser.add_argument(
        "--recomputed", action="store_true", help="Expect locally regenerated residuals"
    )
    parser.add_argument("--quiet", action="store_true")
    return parser


def main() -> None:
    parser = make_parser()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
