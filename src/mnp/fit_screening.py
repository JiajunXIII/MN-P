"""Fit both Table 1 linear readouts from features and labels, without archived predictions."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from .data import CU, sha256
from .matrices import checked_matrix
from .protocol import SCREEN_COUNTS
from .readout import LinearConfig, fit_transform, train_linear
from .roster import RUNTIME_SHA256, Record, load_runtime
from .run_info import record_environment
from .screening import (
    CLASSES,
    FORMAT,
    SPACES,
    Probe,
    TestSet,
    closed_class,
    report,
    validate_probe,
)

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Targets:
    train: np.ndarray
    dev: np.ndarray
    label: np.ndarray
    classes: np.ndarray
    groups: np.ndarray
    test: TestSet


def select_targets(rows: list[Record], smoke: bool) -> Targets:
    splits = np.asarray([r.split for r in rows])
    y = np.array([r.label for r in rows], dtype=np.int64)
    classes = {label: i for i, label in enumerate(CLASSES)}
    targets = np.array([classes.get(r.source, -1) if r.label else -1 for r in rows], dtype=np.int64)
    # The legacy sampler sorts strings as ASV fake, ASV real, codec fake, codec real.
    groups = np.array([2 * int(r.domain == "codec") + (1 - r.label) for r in rows], dtype=np.int8)
    train = np.flatnonzero(splits == "train")
    dev = np.flatnonzero(splits == "dev")
    test = np.flatnonzero(splits == "test")
    tc = TestSet(
        test.astype(np.int32),
        y[test].astype(np.int8),
        np.array([rows[i].bucket == CU for i in test], dtype=bool),
        np.array([closed_class(rows[i].source) for i in test], dtype=np.int8),
    )
    tc.validate()
    if (len(train), len(dev), int(y[train].sum())) != (273027, 55269, 235077):
        raise ValueError("Unexpected screening train/dev sizes")
    if not np.array_equal(np.bincount(groups[train]), [22799, 2580, 212278, 35370]):
        raise ValueError("Invalid class balance in training roster")
    if smoke:
        train = _limit(train, groups, targets)
        dev = _limit(dev, groups, targets)
    return Targets(train, dev, y, targets, groups, tc)


def _limit(ids: np.ndarray, groups: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Cover every probe class and both real groups in an explicitly diagnostic run."""
    unique = np.where(labels < 0, 12 + groups, labels)
    return np.sort(np.concatenate([ids[unique[ids] == g][:32] for g in np.unique(unique[ids])]))


def fit_pair(
    matrix: np.ndarray, targets: Targets, cfg: LinearConfig, device: str
) -> tuple[Probe, dict]:
    train, dev = targets.train, targets.dev
    stats, x = fit_transform(matrix, train)
    binary = train_linear(x, targets.label, train, dev, targets.groups[train], 1, cfg, device)
    train_fake = train[targets.classes[train] >= 0]
    dev_fake = dev[targets.classes[dev] >= 0]
    probe = train_linear(
        x,
        targets.classes,
        train_fake,
        dev_fake,
        targets.classes[train_fake],
        len(CLASSES),
        cfg,
        device,
    )
    heads = Probe(
        *(torch.from_numpy(v) for v in stats), binary.weight, binary.bias, probe.weight, probe.bias
    )
    history = {
        "binary": {"best_epoch": binary.best_epoch, "history": binary.history},
        "source": {"best_epoch": probe.best_epoch, "history": probe.history},
    }
    return heads, history


def _tensors(model: Probe) -> dict[str, torch.Tensor]:
    return {f.name: getattr(model, f.name).contiguous() for f in fields(Probe)}


def one_space(
    name: str,
    dim: int,
    features: Path,
    directory: Path,
    targets: Targets,
    cfg: LinearConfig,
    args: argparse.Namespace,
) -> tuple[Probe, str, tuple[float, float, float] | None]:
    matrix, digest = checked_matrix(features, name, dim)
    path = directory / f"{name}.safetensors"
    record = directory / f"{name}.json"
    contract = {
        "runtime": RUNTIME_SHA256,
        "matrix": digest,
        "config": asdict(cfg),
        "device": args.device,
        "smoke": args.smoke,
        "name": name,
    }
    if args.resume and record.exists():
        saved = json.loads(record.read_text(encoding="utf-8"))
        if saved["contract"] != contract or sha256(path) != saved["digest"]:
            raise ValueError(f"Incompatible or damaged readout cache for {name}")
        model = Probe(**load_file(str(path)))
        LOG.info("Using completed readouts for %s", name)
    else:
        model, history = fit_pair(matrix, targets, cfg, args.device)
        validate_probe(model, dim)
        staged = path.with_suffix(".part.safetensors")
        save_file(_tensors(model), str(staged), metadata={"name": name, "matrix": digest})
        staged.replace(path)
        state = {"contract": contract, **history, "digest": sha256(path)}
        partial = record.with_suffix(".partial.json")
        partial.write_text(json.dumps(state, indent=2, allow_nan=False) + "\n", encoding="utf8")
        partial.replace(record)
        LOG.info(
            "%s best epochs %d / %d",
            name,
            history["binary"]["best_epoch"],
            history["source"]["best_epoch"],
        )
    validate_probe(model, dim)
    if args.smoke:
        return model, digest, None
    return model, digest, model.evaluate(matrix, targets.test, torch.device(args.device))


def run(args: argparse.Namespace) -> None:
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    requested = args.spaces or [c for c, _, _ in SPACES]
    if len(set(requested)) != len(requested):
        raise ValueError("Duplicate candidate")
    torch.set_float32_matmul_precision("highest")
    cfg = LinearConfig(epochs=1, batch_size=128) if args.smoke else LinearConfig()
    contract = {
        **SCREEN_COUNTS,
        "mode": "fit",
        "spaces": requested,
        "runtime": RUNTIME_SHA256,
        "smoke": args.smoke,
        "config": asdict(cfg),
        "device": args.device,
    }
    runfile = args.output / "run.json"
    if args.resume:
        if json.loads(runfile.read_text(encoding="utf8"))["config"] != contract:
            raise ValueError("Changing spaces, mode or protocol requires a new directory")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        record_environment(args.output, contract, args.device)
    targets = select_targets(load_runtime(args.runtime), args.smoke)
    tests = targets.test
    payload = {f"test.{f.name}": torch.from_numpy(getattr(tests, f.name)) for f in fields(TestSet)}
    hashes = {}
    rows = []
    for code, name, dim in SPACES:
        if code not in requested:
            continue
        model, digest, metrics = one_space(
            name, dim, args.features, args.output, targets, cfg, args
        )
        hashes[name] = digest
        payload.update({f"{name}.{key}": val for key, val in _tensors(model).items()})
        if metrics is not None:
            rows.append((code, name, *metrics))
            LOG.info(
                "%s EER %.6f%% CU %.6f%% Source F1 %.6f",
                code,
                100 * metrics[0],
                100 * metrics[1],
                metrics[2],
            )
    if args.smoke:
        LOG.info("Diagnostic training completed. No paper metrics or combined bundle produced.")
        return
    rows.sort(key=lambda row: row[2])
    table = args.output / "table1.partial.csv"
    with table.open("w", encoding="utf8", newline="") as handle:
        report(handle, rows)
    table.replace(args.output / "table1.csv")
    report(sys.stdout, rows)
    if len(rows) == len(SPACES):
        staged = args.output / "screening.part.safetensors"
        save_file(
            payload,
            str(staged),
            metadata={FORMAT: json.dumps(hashes, sort_keys=True)},
        )
        staged.replace(args.output / "screening.safetensors")


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("runtime", "features", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--spaces", nargs="+", choices=[c for c, _, _ in SPACES])
    parser.add_argument(
        "--smoke", action="store_true", help="One diagnostic epoch on reduced train/dev rows"
    )
    parser.add_argument(
        "--resume", action="store_true", help="Reuse completed candidate pairs after digest checks"
    )
    return parser


def main() -> None:
    parser = make_parser()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
