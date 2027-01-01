"""Models, tensor-only inference format and epoch-boundary recovery for Table 3."""

from __future__ import annotations

import json
import random
from dataclasses import MISSING, asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from ..ablation import SequenceHead
from ..checkpoint_io import commit_progress, committed_best, write_history
from ..data import SEEDS, Stats
from ..model import Head
from ..weights import XLSR_REVISION, check_metadata
from .splits import ROSTER_HASH

FORMAT = "mn-p-table3-v1"


@dataclass(frozen=True)
class Config:
    system: str
    seed: int
    smoke: bool
    b2_hash: str
    residual: str
    batch_size: int = 4
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    patience: int = 5
    improvement: float = 1e-8

    def __post_init__(self) -> None:
        if (
            self.system not in ("m0", "mn-p", "mn-s")
            or self.seed not in SEEDS
            or type(self.seed) is not int
            or type(self.smoke) is not bool
        ):
            raise ValueError("Invalid Table 3 configuration")
        # Check serialized values too, since a checkpoint may have been edited.
        for item in fields(self):
            if item.default is not MISSING and getattr(self, item.name) != item.default:
                raise ValueError(f"Table 3 {item.name} is frozen at {item.default}")
        if self.system == "mn-p":
            if len(self.b2_hash) != 64 or any(c not in "0123456789abcdef" for c in self.b2_hash):
                raise ValueError("MN-P requires the split-specific B2 file hash")
        elif self.b2_hash:
            raise ValueError("Only MN-P uses pooled features")
        if self.residual not in (("demucs", "no-vocals") if self.system == "mn-s" else ("none",)):
            raise ValueError("Only MN-S requires a residual waveform source")

    @property
    def epochs(self) -> int:
        return 1 if self.smoke else 10

    def identity(self) -> dict:
        return {
            "format": FORMAT,
            "xlsr_revision": XLSR_REVISION,
            "manifest": ROSTER_HASH[self.seed],
            "settings": asdict(self),
            "epochs": self.epochs,
        }


def make_head(name: str) -> nn.Module:
    return SequenceHead() if name == "mn-s" else Head(name + "-aasist")


@dataclass(frozen=True)
class Detector:
    cfg: Config
    head: nn.Module
    threshold: float
    stats: Stats | None


def check_state(cfg: Config, threshold: float, stats: Stats | None) -> None:
    if not 0 <= threshold <= 1.000001:
        raise ValueError("Invalid Table 3 dev threshold")
    if (cfg.system == "mn-p") != (stats is not None):
        raise ValueError("Only MN-P requires train-only statistics")
    if stats is not None:
        check_metadata(threshold, stats)


def save_best(
    path: Path, head: nn.Module, cfg: Config, threshold: float, stats: Stats | None
) -> None:
    check_state(cfg, threshold, stats)
    tensors = {k: v.detach().cpu().contiguous() for k, v in head.state_dict().items()}
    if stats is not None:
        tensors.update(
            {"b2.mean": torch.from_numpy(stats[0]), "b2.std": torch.from_numpy(stats[1])}
        )
    meta = {
        "format": FORMAT,
        "config": json.dumps(cfg.identity(), sort_keys=True),
        "threshold": repr(float(threshold)),
    }
    temporary = path.with_suffix(".part")
    save_file(tensors, str(temporary), metadata=meta)
    temporary.replace(path)


def load_best(path: Path, smoke: bool) -> Detector:
    """Reject main heads, inference-only legacy MN-S files and non-comparable split metadata."""
    with safe_open(str(path), framework="pt", device="cpu") as source:
        meta = source.metadata() or {}
        if meta.get("format") != FORMAT:
            raise ValueError("Expected a fresh Table 3 checkpoint trained with mnp.small")
        config = json.loads(meta["config"])
        cfg = Config(**config["settings"])
        if config != cfg.identity():
            raise ValueError("Table 3 checkpoint provenance mismatch")
        if cfg.smoke and not smoke:
            raise ValueError("Only --smoke can use a diagnostic checkpoint")
        keys = source.keys()
        tensors = {k: source.get_tensor(k) for k in keys}
    stats = None
    if cfg.system == "mn-p":
        if not {"b2.mean", "b2.std"}.issubset(tensors):
            raise ValueError("Missing B2 statistics")
        stats = (tensors.pop("b2.mean").numpy(), tensors.pop("b2.std").numpy())
    threshold = float(meta["threshold"])
    check_state(cfg, threshold, stats)
    head = make_head(cfg.system)
    expected = head.state_dict()
    if tensors.keys() != expected.keys() or any(
        not torch.isfinite(v).all() or v.dtype != expected[k].dtype for k, v in tensors.items()
    ):
        raise ValueError("Invalid Table 3 detector tensors")
    head.load_state_dict(tensors, strict=True)
    return Detector(cfg, head.eval(), threshold, stats)


def checkpoint(
    directory: Path,
    cfg: Config,
    head: nn.Module,
    optimizer: torch.optim.Optimizer,
    history: list[dict],
    device: str,
    improved: bool = False,
) -> None:
    generator, np_values, *tail = np.random.get_state()
    state = {
        "identity": cfg.identity(),
        "device": device,
        "history": history,
        "head": head.state_dict(),
        "optimizer": optimizer.state_dict(),
        "python_rng": random.getstate(),
        "numpy_rng": [generator, np_values.tolist(), *tail],
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state() if device == "cuda" else None,
    }
    commit_progress(directory, state, improved=improved)


def restore(
    directory: Path, cfg: Config, head: nn.Module, optimizer: torch.optim.Optimizer, device: str
) -> list[dict]:
    state = torch.load(directory / "latest.pt", map_location="cpu", weights_only=True)
    if state["identity"] != cfg.identity() or state["device"] != device:
        raise ValueError("Resume requires the same Table 3 inputs, system, seed and device type")
    path = committed_best(directory, state)
    history = state["history"]
    best = load_best(path, cfg.smoke)
    selected = next((row for row in reversed(history) if row["improved"]), None)
    if not selected or best.cfg != cfg or best.threshold != selected["threshold"]:
        raise ValueError("Invalid best checkpoint or training history")
    head.load_state_dict(state["head"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    random.setstate(state["python_rng"])
    generator, values, *tail = state["numpy_rng"]
    np.random.set_state((generator, np.array(values, dtype=np.uint32), *tail))
    torch.set_rng_state(state["torch_rng"])
    if device == "cuda":
        torch.cuda.set_rng_state(state["cuda_rng"])
    write_history(directory, history)
    return history
