"""Publish a consistent local resume state and a standalone best detector."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from .data import sha256

PENDING = "best.pending.safetensors"
BEST = "best.safetensors"


def _digest(path: Path) -> str | None:
    return sha256(path) if path.is_file() else None


def write_history(directory: Path, history: list[dict]) -> None:
    """Keep the human-readable copy in sync with the authoritative local state."""
    partial = directory / "history.partial.json"
    partial.write_text(json.dumps(history, indent=2, allow_nan=False) + "\n", encoding="utf8")
    partial.replace(directory / "history.json")


def committed_best(directory: Path, state: dict) -> Path:
    """Finish publication after a crash only when both sides of the change match."""
    best, staged = directory / BEST, directory / PENDING
    expected = state.get("best_sha256")
    current = _digest(best)
    if expected and current == expected:
        return best
    if (
        expected
        and "previous_best_sha256" in state
        and current == state["previous_best_sha256"]
        and _digest(staged) == expected
    ):
        staged.replace(best)
        return best
    raise ValueError("The best checkpoint does not match the recovery state")


def commit_progress(directory: Path, state: dict, *, improved: bool = False) -> None:
    """The latest.pt rename is the commit point. Keep the last good best until then."""
    previous = _digest(directory / BEST)
    best_hash = sha256(directory / PENDING) if improved else previous
    if state["history"] and best_hash is None:
        raise ValueError("Recovery requires a best checkpoint after the first epoch")
    if improved and not state["history"]:
        raise ValueError("Mid-epoch recovery cannot commit a new best checkpoint")
    committed = {**state, "best_sha256": best_hash}
    if improved:
        committed["previous_best_sha256"] = previous
    pending = directory / "latest.part.pt"
    torch.save(committed, pending)
    pending.replace(directory / "latest.pt")
    if improved:
        (directory / PENDING).replace(directory / BEST)
    if state.get("batch", 0) == 0:
        write_history(directory, state["history"])
