"""B6 hierarchical XLS-R descriptors and the original train-only IPCA workflow."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor
from torch.nn.functional import cosine_similarity
from tqdm import tqdm

from ..data import sha256
from ..weights import Encoder

if TYPE_CHECKING:
    from sklearn.decomposition import IncrementalPCA
    from sklearn.preprocessing import StandardScaler

RAW_DIM = 12_363
IPCA_BATCH = 4096
COMPONENTS = 256
BANKS = ((4, 5, 6, 7), (8, 9, 10, 11), (-4, -3, -2, -1))
PAIRS = ((0, 1), (0, 2), (1, 2))
FRAMES = 199
CHANNELS = 1024
TRAIN_ROWS = 273_410


def resolve_precision(device: str, requested: str) -> str:
    """Match the archived fp16 XLS-R pass on CUDA and run in float32 on CPU."""
    if requested not in {"auto", "fp16", "fp32"}:
        raise ValueError(f"Unknown B6 precision {requested}")
    if requested == "auto":
        return "fp16" if device.startswith("cuda") else "fp32"
    if requested == "fp16" and not device.startswith("cuda"):
        raise ValueError("B6 fp16 requires CUDA. Use --b6-precision fp32 for CPU.")
    return requested


def projection_batches(
    count: int, kept: np.ndarray, batch: int, completed: int
) -> Iterator[tuple[int, int, np.ndarray]]:
    """Transform on the pre-filter grid and retain the original order of normal rows."""
    if (
        batch < 1
        or kept.ndim != 1
        or kept.dtype.kind not in "iu"
        or not len(kept)
        or kept[0] < 0
        or kept[-1] >= count
        or not np.all(kept[1:] > kept[:-1])
        or not 0 <= completed <= len(kept)
    ):
        raise ValueError("Invalid retained B6 positions")
    left = 0
    for start in range(0, count, batch):
        end = min(start + batch, count)
        right = int(kept.searchsorted(end))
        if left < completed < right:
            raise ValueError("Resume cursor is not at a projection batch boundary")
        if right > left and right > completed:
            yield start, end, kept[left:right] - start
        left = right


def _temporal(x: Tensor) -> Tensor:
    q = torch.quantile(x, x.new_tensor([0.25, 0.50, 0.75]), dim=1)
    return torch.stack(
        [
            x.mean(1),
            x.std(1, unbiased=False),
            x.amin(1),
            x.amax(1),
            *q.unbind(),
            x.diff(dim=1).abs().mean(1),
        ],
        dim=1,
    )


def bank_features(states: tuple[Tensor, ...]) -> Tensor:
    """Retain the paper's ordering across bank, pair and temporal blocks."""
    if len(states) != 25:
        raise ValueError("B6 expects the embedding and 24 XLS-R hidden layers")
    banks = [torch.stack([states[i] for i in group]).mean(0).float() for group in BANKS]
    pooled = [(x.mean(1), x.std(1, unbiased=False)) for x in banks]
    parts = [value for pair in pooled for value in pair]
    for i, j in PAIRS:
        parts.extend((x - y).abs() for x, y in zip(pooled[i], pooled[j], strict=True))
    parts.extend(cosine_similarity(pooled[i][0], pooled[j][0], dim=1)[:, None] for i, j in PAIRS)
    for i, j in PAIRS:
        x, y = banks[i], banks[j]
        parts.extend(
            [
                _temporal(cosine_similarity(x, y, dim=2)),
                _temporal(torch.linalg.vector_norm(x - y, dim=2)),
                _temporal((x - y).abs().mean(2)),
            ]
        )
    return torch.cat(parts, 1)


class Hierarchy:
    """Use all encoder states, including the banks outside the ten-layer detector."""

    def __init__(self, directory: Path, device: str, precision: str = "auto") -> None:
        self.dtype = (
            torch.float16 if resolve_precision(device, precision) == "fp16" else torch.float32
        )
        self.encoder = Encoder(directory).model.eval().to(device)
        self.encoder.to(dtype=self.dtype)

    @torch.inference_mode()
    def __call__(self, waves: Tensor) -> np.ndarray:
        # B6 uses per-utterance normalization. The Table 2 detector uses raw amplitudes.
        waves = waves.float()
        mean = waves.mean(1, keepdim=True)
        std = waves.std(1, keepdim=True, unbiased=False).clamp(min=1e-8)
        inputs = ((waves - mean) / std).to(dtype=self.dtype).contiguous()
        out = self.encoder(inputs, output_hidden_states=True)
        if out.hidden_states[0].shape != (len(waves), FRAMES, CHANNELS):
            raise ValueError("Expected XLS-R outputs with shape [B,199,1024]")
        values = bank_features(out.hidden_states)
        if values.shape != (len(waves), RAW_DIM) or not values.isfinite().all():
            raise ValueError("Invalid B6 raw representation")
        return values.cpu().numpy()


def _blocks(count: int, batch: int, n_components: int) -> list[tuple[int, int]]:
    """Merge a short tail into the previous batch, exactly as in the experiment."""
    if min(count, batch) < n_components or n_components <= 0:
        raise ValueError("Insufficient samples per PCA batch")
    blocks = []
    start = 0
    while start < count:
        end = min(start + batch, count)
        if count - end < n_components:
            end = count
        blocks.append((start, end))
        start = end
    return blocks


def _checkpoint(path: Path, key: str, pca: IncrementalPCA, scaler: StandardScaler) -> None:
    """Only numeric estimator attributes are stored. No executable pickle is needed."""
    arrays = {
        "scaler_mean": scaler.mean_,
        "scaler_scale": scaler.scale_,
        "scaler_var": scaler.var_,
        "key": np.array(key),
        "components": pca.components_,
        "singular_values": pca.singular_values_,
        "explained_variance_ratio": pca.explained_variance_ratio_,
        "explained_variance": pca.explained_variance_,
        "mean": pca.mean_,
        "var": pca.var_,
        "n_samples_seen": pca.n_samples_seen_,
        "noise_variance": pca.noise_variance_,
    }
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as out:
        np.savez(out, **arrays)
    tmp.replace(path)


def _restore(
    path: Path,
    key: str,
    pca: IncrementalPCA,
    scaler: StandardScaler,
    *,
    frozen_shape: tuple[int, int] | None = None,
) -> int:
    with np.load(path, allow_pickle=False) as state:
        if frozen_shape is not None:
            samples, width = frozen_shape
            scaler.n_samples_seen_ = samples
            scaler.n_features_in_ = width
            for name in ("mean", "var", "scale"):
                value = state["scaler_" + name]
                if value.shape != (width,) or not np.isfinite(value).all():
                    raise ValueError(f"Invalid saved scaler array {name}")
                setattr(scaler, name + "_", value)
            if np.any(scaler.scale_ <= 0) or np.any(scaler.var_ < 0):
                raise ValueError("Invalid saved scaler scale or variance")
        if not (
            state["key"].item() == key
            and np.array_equal(state["scaler_mean"], scaler.mean_)
            and np.array_equal(state["scaler_scale"], scaler.scale_)
        ):
            raise ValueError("PCA checkpoint belongs to different raw data or parameters")
        pca.n_components_ = pca.n_components
        pca.n_features_in_ = scaler.n_features_in_
        width, dim = pca.n_features_in_, pca.n_components_
        shapes = {
            "components": (dim, width),
            "singular_values": (dim,),
            "explained_variance_ratio": (dim,),
            "explained_variance": (dim,),
            "mean": (width,),
            "var": (width,),
            "noise_variance": (),
        }
        for name, shape in shapes.items():
            value = state[name]
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid PCA checkpoint array {name}")
            setattr(pca, name + "_", value)
        seen = state["n_samples_seen"].item()
        if seen != int(seen) or seen <= 0:
            raise ValueError("Invalid PCA sample count")
        if frozen_shape is not None and seen != frozen_shape[0]:
            raise ValueError("Projected rows require a fully fitted PCA")
        pca.n_samples_seen_ = int(seen)
    return pca.n_samples_seen_


def fit_projection(
    raw: np.ndarray,
    train: np.ndarray,
    checkpoint: Path,
    raw_hash: str,
    *,
    n_components: int = COMPONENTS,
    batch: int = IPCA_BATCH,
    resume: bool = False,
    frozen_sha256: str | None = None,
) -> tuple[StandardScaler, IncrementalPCA]:
    """Fit on all pre-filter training rows, including those with low energy."""
    from sklearn.decomposition import IncrementalPCA
    from sklearn.preprocessing import StandardScaler

    if raw.ndim != 2 or raw.shape[1] < n_components or raw.dtype != np.float32:
        raise ValueError("Expected a float32 raw matrix with enough columns")
    if (
        train.ndim != 1
        or train.dtype.kind not in "iu"
        or not len(train)
        or train.min() < 0
        or train.max() >= len(raw)
    ):
        raise ValueError("Invalid B6 training indices")
    if batch < 1 or not np.all(train[1:] > train[:-1]):
        raise ValueError("B6 needs a positive batch and strictly increasing training rows")
    if checkpoint.exists() and not resume:
        raise FileExistsError(checkpoint)
    key_base = f"{raw_hash}:{n_components}:{batch}:{version('scikit-learn')}:{version('scipy')}"
    key = hashlib.sha256(key_base.encode() + train.astype("<i8").tobytes()).hexdigest()
    pca_batch = max(batch, n_components * 2)
    blocks = _blocks(len(train), pca_batch, n_components)
    scaler = StandardScaler()
    pca = IncrementalPCA(n_components=n_components, batch_size=pca_batch)
    if frozen_sha256 is not None:
        if not resume or sha256(checkpoint) != frozen_sha256:
            raise ValueError("B6 projection checkpoint SHA-256 changed")
        _restore(checkpoint, key, pca, scaler, frozen_shape=(len(train), raw.shape[1]))
        return scaler, pca
    for i in tqdm(range(0, len(train), batch), desc="B6 scaler", mininterval=10, disable=None):
        scaler.partial_fit(np.asarray(raw[train[i : i + batch]], dtype=np.float32))
    done = 0
    if resume and checkpoint.exists():
        done = _restore(checkpoint, key, pca, scaler)
        if done not in {end for _, end in blocks}:
            raise ValueError("PCA checkpoint does not end on a batch boundary")
    for start, end in tqdm(blocks, desc="B6 PCA", mininterval=10, disable=None):
        if end <= done:
            continue
        x = scaler.transform(np.asarray(raw[train[start:end]], dtype=np.float32))
        pca.partial_fit(x)
        _checkpoint(checkpoint, key, pca, scaler)
    return scaler, pca
