"""Safetensors for distribution and local PyTorch state for resuming AdamW."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from ..checkpoint_io import commit_progress, committed_best, write_history
from ..data import PAPER_FILES, SEEDS
from ..weights import XLSR_REVISION
from .models import SYSTEMS, Baseline

FORMAT = "mn-p-baseline-v1"


@dataclass(frozen=True)
class Detector:
    model: Baseline
    seed: int
    threshold: float
    smoke: bool


def _metadata(system: str, seed: int, threshold: float, smoke: bool) -> dict:
    if (
        system not in SYSTEMS
        or type(seed) is not int
        or seed not in SEEDS
        or type(smoke) is not bool
    ):
        raise ValueError("Invalid model, seed or smoke identity")
    if (
        not isinstance(threshold, float)
        or not math.isfinite(threshold)
        or not 0 <= threshold <= 1.000001
    ):
        raise ValueError("Invalid development threshold")
    return {
        "format": FORMAT,
        "system": system,
        "seed": seed,
        "threshold": threshold,
        "smoke": smoke,
        "xlsr_revision": XLSR_REVISION,
        "manifest_sha256": PAPER_FILES["manifest.csv"],
    }


def save_detector(path: Path, head: Baseline, seed: int, threshold: float, *, smoke: bool) -> None:
    """Store no encoder weights, raw training state, paths or original data."""
    meta = _metadata(head.system, seed, float(threshold), smoke)
    tensors = {k: v.detach().cpu().contiguous() for k, v in head.state_dict().items()}
    if not all(torch.isfinite(v).all() for v in tensors.values()):
        raise ValueError("Invalid baseline weights")
    save_file(tensors, str(path), metadata={"baseline": json.dumps(meta, sort_keys=True)})


def load_detector(path: Path, *, smoke: bool = False) -> Detector:
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = json.loads((f.metadata() or {}).get("baseline", "{}"))
        if (
            not isinstance(meta, dict)
            or meta.get("format") != FORMAT
            or not {"system", "seed", "threshold", "smoke"}.issubset(meta)
        ):
            raise ValueError("Not a Table 2 baseline checkpoint")
        system, seed, threshold = meta["system"], meta["seed"], meta["threshold"]
        if meta != _metadata(system, seed, threshold, meta["smoke"]):
            raise ValueError("Baseline checkpoint metadata mismatch")
        if meta["smoke"] and not smoke:
            raise ValueError("Use --smoke for diagnostic baseline weights")
        model = Baseline(system)
        expected = model.state_dict()
        names = f.keys()
        if set(names) != set(expected):
            raise ValueError("Invalid baseline checkpoint key set")
        tensors = {name: f.get_tensor(name) for name in names}
    for name, value in tensors.items():
        if (
            value.dtype != expected[name].dtype
            or value.shape != expected[name].shape
            or not torch.isfinite(value).all()
        ):
            raise ValueError(f"Invalid baseline tensor {name}")
    model.load_state_dict(tensors, strict=True)
    return Detector(model.eval(), seed, threshold, meta["smoke"])


def save_progress(
    directory: Path,
    metadata: dict,
    model: Baseline,
    optimizer: torch.optim.Optimizer,
    history: list[dict],
    batch: int,
    loss_sum: float,
    count: int,
    improved: bool = False,
) -> None:
    """Save at an optimizer boundary. The previous complete file survives interrupted writes."""
    state = {
        "metadata": metadata,
        "history": history,
        "batch": batch,
        "loss_sum": loss_sum,
        "count": count,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "cpu_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state() if metadata["device"] == "cuda" else None,
    }
    commit_progress(directory, state, improved=improved)


def validate_history(history: list[dict], metadata: dict) -> dict | None:
    """Use the same minimum-loss and patience rules as the training loop."""
    if len(history) > metadata["epochs"]:
        raise ValueError("Too many epochs in baseline history")
    winner = None
    stale = 0
    best = math.inf
    for epoch, row in enumerate(history, 1):
        value = row["dev_loss"]
        improved = value < best - metadata["tolerance"]
        if (
            stale >= metadata["patience"]
            or row["epoch"] != epoch
            or not math.isfinite(value)
            or value < 0
            or not 0 <= row["threshold"] <= 1.000001
            or row["improved"] is not improved
        ):
            raise ValueError("Invalid development history in baseline checkpoint")
        if improved:
            best, winner = value, row
        stale = 0 if improved else stale + 1
        if row["stale"] != stale:
            raise ValueError("Invalid patience history in baseline checkpoint")
    return winner


def restore_progress(
    directory: Path, metadata: dict, model: Baseline, optimizer: torch.optim.Optimizer
) -> tuple[list[dict], int, float, int]:
    state = torch.load(directory / "latest.pt", map_location="cpu", weights_only=True)
    if state["metadata"] != metadata:
        raise ValueError("Incompatible baseline run, device, input or configuration")
    history = state["history"]
    winner = validate_history(history, metadata)
    if winner is not None:
        best = committed_best(directory, state)
        saved = load_detector(best, smoke=metadata["smoke"])
        if (saved.model.system, saved.seed, saved.smoke, saved.threshold) != (
            model.system,
            metadata["seed"],
            metadata["smoke"],
            winner["threshold"],
        ):
            raise ValueError("Model identity or development threshold changed")
    model.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["cpu_rng"])
    if metadata["device"] == "cuda":
        torch.cuda.set_rng_state(state["cuda_rng"])
    write_history(directory, history)
    return history, int(state["batch"]), float(state["loss_sum"]), int(state["count"])
