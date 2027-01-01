"""Exact XLS-R provenance and a tensor-only detector interchange format."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor, nn

from .data import PAPER_FILES, Inputs, Stats, fit_stats, sha256, standardize
from .model import LAYERS, Head

XLSR_REVISION = "1a640f32ac3e39899438a2931f9924c02f080a54"
XLSR_HASHES = {
    "config.json": "0bffa0d0e98153e883b828d86491f3c6062cb563dc9d7a9cfd1790da30c286ac",
    "pytorch_model.bin": "d5e490574712ad0a6736923b9ed11d4cd51c78609c36205f704fc4e87b11d2e0",
}
FORMAT = "mn-p-v1"


def check_metadata(threshold: float, stats: Stats) -> None:
    if not math.isfinite(threshold) or not 0 <= threshold <= 1.000001:
        raise ValueError("Invalid dev EER threshold")
    for array in stats:
        if array.dtype != np.float32 or array.shape != (127,) or not np.isfinite(array).all():
            raise ValueError("Expected 127 finite float32 statistics")
    if (stats[1] <= 0).any():
        raise ValueError("Invalid normalization scale")


class Encoder(nn.Module):
    """Frozen XLS-R-300M, shared across seeds and detector variants."""

    def __init__(self, directory: Path) -> None:
        super().__init__()
        from transformers import Wav2Vec2Model

        for filename, expected in XLSR_HASHES.items():
            if sha256(directory / filename) != expected:
                raise ValueError(
                    f"Expected facebook/wav2vec2-xls-r-300m at {XLSR_REVISION}: {filename}"
                )
        self.model = (
            Wav2Vec2Model.from_pretrained(
                str(directory),
                output_hidden_states=True,
                local_files_only=True,
                use_safetensors=False,
            )
            .requires_grad_(False)
            .eval()
        )

    @torch.no_grad()
    def forward(self, waveforms: Tensor) -> Tensor:
        self.model.eval()
        result = self.model(waveforms, output_hidden_states=True)
        # Layer 24 is also the final normalized output of this XLS-R checkpoint.
        states = [result.hidden_states[i] for i in LAYERS[:-1]] + [result.last_hidden_state]
        return torch.stack(states, dim=1)


@dataclass(frozen=True)
class Detector:
    head: Head
    seed: int
    threshold: float
    stats: Stats
    smoke: bool = False
    feature_hash: str = PAPER_FILES["b2.npy"]

    def validate_inputs(self, inputs: Inputs, *, diagnostic: bool = False) -> None:
        if self.smoke and not diagnostic:
            raise ValueError("Training smoke weights are restricted to --smoke")
        if not self.head.uses_b2:
            return
        if inputs.b2 is None:
            raise ValueError("MN-P requires --inputs with B2 features. A manifest alone is for M0.")
        if self.feature_hash not in {PAPER_FILES["b2.npy"], inputs.feature_hash}:
            raise ValueError("Recomputed features differ from the checkpoint training cache")
        # Archived heads keep their original train-only transformation on a regenerated cache.
        if not self.smoke and inputs.feature_hash == self.feature_hash:
            stats = fit_stats(inputs.b2[inputs.select("train")])
            if any(not np.array_equal(x, y) for x, y in zip(self.stats, stats, strict=True)):
                raise ValueError("Checkpoint statistics do not match the training split")

    def scores(self, layers: Tensor, b2: Tensor | None) -> np.ndarray:
        features = None
        if self.head.uses_b2:
            if b2 is None:
                raise ValueError("MN-P requires raw pooled B2 features")
            features = torch.from_numpy(standardize(b2.cpu().numpy(), *self.stats)).to(
                layers.device
            )
        logits = self.head(layers, features).detach().float().cpu()
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite detector output")
        return torch.sigmoid(logits).numpy()


def save_head(
    path: Path,
    head: Head,
    seed: int,
    threshold: float,
    stats: Stats,
    *,
    smoke: bool = False,
    feature_hash: str = PAPER_FILES["b2.npy"],
) -> None:
    """Exclude the encoder, optimizer, RNG and source paths."""
    check_metadata(threshold, stats)
    tensors = {k: v.detach().cpu().contiguous() for k, v in head.state_dict().items()}
    if head.uses_b2:
        tensors["normalizer.mean"] = torch.from_numpy(stats[0].copy())
        tensors["normalizer.std"] = torch.from_numpy(stats[1].copy())
    meta = {
        "format": FORMAT,
        "system": head.name,
        "seed": str(seed),
        "threshold": repr(float(threshold)),
        "xlsr_revision": XLSR_REVISION,
        "smoke": str(smoke).lower(),
        "feature_hash": feature_hash,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path), metadata=meta)


def load_head(path: Path) -> Detector:
    with safe_open(str(path), framework="pt", device="cpu") as source:
        meta = source.metadata() or {}
        if meta.get("format") != FORMAT or meta.get("xlsr_revision") != XLSR_REVISION:
            raise ValueError("Unknown checkpoint format or encoder revision")
        names = source.keys()
        tensors = {key: source.get_tensor(key) for key in names}
    if meta.get("smoke", "false") not in {"false", "true"}:
        raise ValueError("Invalid smoke flag")
    head = Head(meta["system"])
    if head.uses_b2:
        if not {"normalizer.mean", "normalizer.std"}.issubset(tensors):
            raise ValueError("Missing B2 statistics")
        mean = tensors.pop("normalizer.mean").numpy()
        std = tensors.pop("normalizer.std").numpy()
    else:
        mean, std = np.zeros(127, np.float32), np.ones(127, np.float32)
    expected = head.state_dict()
    if tensors.keys() != expected.keys():
        raise ValueError("Missing or unexpected detector tensors")
    for key, value in tensors.items():
        if value.dtype != expected[key].dtype or not torch.isfinite(value).all():
            raise ValueError(f"Invalid tensor: {key}")
    head.load_state_dict(tensors, strict=True)
    threshold = float(meta["threshold"])
    check_metadata(threshold, (mean, std))
    return Detector(
        head.eval(),
        int(meta["seed"]),
        threshold,
        (mean, std),
        meta.get("smoke") == "true",
        meta.get("feature_hash", PAPER_FILES["b2.npy"]),
    )
