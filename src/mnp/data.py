"""Portable split manifest, pooled features and fixed-length waveforms."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np
import soundfile as sf
import torch
from torch import Tensor
from torch.utils.data import Dataset

from .protocol import PAPER_FILES, SEEDS  # noqa: F401

SPLIT_SIZES = {"train": 50758, "dev": 49678, "test": 39996}
CU = "codec_unseen_eval"
BUCKETS = ("vocoder_eval", "codec_seen_eval", CU, "codec_alm_eval")
Stats = tuple[np.ndarray, np.ndarray]


def sha256(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


@dataclass(frozen=True)
class Row:
    id: int
    path: str
    split: str
    label: int
    bucket: str


def read_rows(path: Path) -> list[Row]:
    """IDs refer to the original runtime_index. Array positions refer to this CSV."""
    rows = []
    ids, paths = set(), set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["id", "path", "split", "label", "bucket"]:
            raise ValueError("Expected columns id,path,split,label,bucket")
        for item in reader:
            p = item["path"]
            i = int(item["id"])
            if (
                not p
                or PurePosixPath(p).is_absolute()
                or ".." in p.split("/")
                or ":" in p
                or "\\" in p
                or not p.endswith(".wav")
                or str(PurePosixPath(p)) != p
            ):
                raise ValueError(f"Unsafe audio path on line {reader.line_num}")
            if i in ids or p.casefold() in paths:
                raise ValueError(f"duplicate row or audio path on line {reader.line_num}")
            if i < 0 or item["label"] not in ("0", "1") or item["split"] not in SPLIT_SIZES:
                raise ValueError(f"Invalid row {reader.line_num}")
            buckets = BUCKETS if item["split"] == "test" else ("train_dev",)
            if item["bucket"] not in buckets:
                raise ValueError(f"Invalid bucket for row {reader.line_num}")
            rows.append(Row(i, p, item["split"], int(item["label"]), item["bucket"]))
            ids.add(i)
            paths.add(p.casefold())
    if not rows:
        raise ValueError("Empty split manifest")
    return rows


def check_paper_split(rows: list[Row]) -> None:
    if Counter(r.split for r in rows) != SPLIT_SIZES:
        raise ValueError("Expected the paper split of 50758 / 49678 / 39996 utterances")
    if Counter(r.split for r in rows if r.label) != {"train": 45598, "dev": 44592, "test": 22220}:
        raise ValueError("Unexpected fake count in paper split")
    expected = {(bucket, label): 4444 for bucket in BUCKETS for label in (0, 1)}
    expected[("vocoder_eval", 1)] = 8888
    if Counter((r.bucket, r.label) for r in rows if r.split == "test") != expected:
        raise ValueError("Unexpected binary counts in test buckets")


def check_b2(x: np.ndarray) -> None:
    if x.ndim != 2 or x.shape[1] != 127 or len(x) == 0 or x.dtype != np.float32:
        raise ValueError("Expected a non-empty float32 matrix with shape [N,127]")
    if not np.isfinite(x).all():
        raise ValueError("Non-finite B2 feature")


def load_manifest(path: Path) -> list[Row]:
    """Load the frozen Table 2 roster without requiring a residual matrix."""
    if sha256(path) != PAPER_FILES["manifest.csv"]:
        raise ValueError("Expected the paper manifest in its original order")
    rows = read_rows(path)
    check_paper_split(rows)
    return rows


def fit_stats(train: np.ndarray) -> Stats:
    """The actual MN-P runs reject non-finite input before fitting the transform."""
    check_b2(train)
    mu = train.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = train.std(axis=0, dtype=np.float64).astype(np.float32)
    return mu, np.where(std < 1e-6, 1.0, std).astype(np.float32)


def standardize(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    check_b2(x)
    if mean.shape != (127,) or std.shape != (127,) or (std <= 0).any():
        raise ValueError("Invalid B2 statistics")
    z = ((x - mean) / std).astype(np.float32)
    check_b2(z)
    return z


@dataclass(frozen=True)
class Inputs:
    rows: list[Row]
    b2: np.ndarray | None
    feature_hash: str = PAPER_FILES["b2.npy"]

    def select(self, split: str) -> np.ndarray:
        return np.array(
            [i for i, row in enumerate(self.rows) if row.split == split], dtype=np.int64
        )

    @classmethod
    def from_manifest(cls, path: Path) -> Inputs:
        """Waveform-only systems never need to load a residual feature matrix."""
        return cls(load_manifest(path), None, "")

    @classmethod
    def resolve(cls, root: Path | None, manifest: Path | None, recomputed: bool) -> Inputs:
        """Choose a single paper input source. A manifest alone is valid only for M0."""
        if (root is None) == (manifest is None):
            raise ValueError("Select exactly one of --inputs or --manifest")
        if manifest is not None:
            if recomputed:
                raise ValueError("--recomputed requires a complete --inputs directory")
            return cls.from_manifest(manifest)
        return cls.load(root, recomputed=recomputed)

    @classmethod
    def load(cls, root: Path, *, recomputed: bool = False) -> Inputs:
        hashes = json.loads((root / "inputs.json").read_text(encoding="utf-8"))
        if not isinstance(hashes, dict) or not hashes:
            raise ValueError("Invalid Table 2 input descriptor")
        required = dict(PAPER_FILES)
        if recomputed and hashes.get("b2.npy") != PAPER_FILES["b2.npy"]:
            if hashes.get("source") != "recomputed":
                raise ValueError("Expected a recomputed B2 cache")
            if "b2.npy" not in hashes:
                raise ValueError("Missing recomputed digest")
            required["b2.npy"] = hashes["b2.npy"]
        for file, expected in required.items():
            if hashes.get(file) != expected or sha256(root / file) != expected:
                raise ValueError(f"SHA-256 mismatch: {file}")
        rows = read_rows(root / "manifest.csv")
        check_paper_split(rows)
        b2 = np.load(root / "b2.npy", mmap_mode="r", allow_pickle=False)
        check_b2(b2)
        if len(rows) != len(b2):
            raise ValueError("Feature rows do not match the manifest")
        return cls(rows, b2, required["b2.npy"])


def read_audio(path: Path) -> np.ndarray:
    """Read the paper input without amplitude normalization, crop or silent padding."""
    wave, rate = sf.read(str(path), dtype="float32")
    if rate != 16000 or wave.shape != (64000,) or not np.isfinite(wave).all():
        raise ValueError(f"Expected a finite mono 4 s 16 kHz waveform: {path.name}")
    return wave


class AudioRows(Dataset):
    """Return audio, raw pooled residual and binary label in manifest order."""

    def __init__(self, inputs: Inputs, indices: np.ndarray, audio: Path) -> None:
        self.rows = [inputs.rows[idx] for idx in indices]
        self.features = (
            np.asarray(inputs.b2[indices])
            if inputs.b2 is not None
            else np.empty((len(indices), 0), dtype=np.float32)
        )
        self.audio = audio

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor, int]:
        row = self.rows[idx]
        return (
            torch.from_numpy(read_audio(self.audio / row.path)),
            torch.from_numpy(self.features[idx]),
            row.label,
        )
