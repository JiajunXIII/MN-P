"""Provenance checks for archived matrices and newly extracted Table 1 features."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

from .data import sha256
from .protocol import B2_NAME, RUNTIME_SHA256, SPACES
from .roster import NORMAL_COUNT
from .screening import feature_path


def matrix_digests() -> dict[str, str]:
    locations = (
        Path(__file__).resolve().parents[2] / "protocol/matrices.sha256",
        Path(sys.prefix) / "share/mnp/matrices.sha256",
    )
    source = next((p for p in locations if p.is_file()), None)
    if source is None:
        raise FileNotFoundError("Missing protocol/matrices.sha256")
    records = {}
    for entry in source.read_text(encoding="utf-8").splitlines():
        digest, name = entry.split("  ", 1)
        if name in records or not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise ValueError("Duplicate or invalid matrix digest")
        records[name] = digest
    if set(records) != {name + ".npy" for _, name, _ in SPACES}:
        raise ValueError("Expected all twelve original digests")
    return records


def validated_matrix(
    path: Path, name: str, dim: int, runtime_digest: str
) -> tuple[np.ndarray, str]:
    """Match an archived digest or require a complete, correctly labelled extraction."""
    if runtime_digest != RUNTIME_SHA256 or path.name != name + ".npy":
        raise ValueError("Unexpected runtime index or feature filename")
    original = matrix_digests()[path.name]
    actual = sha256(path)
    if actual != original:
        meta = path.with_suffix(".json")
        if not meta.is_file():
            raise ValueError(f"Unrecognized {name} matrix. Keep the JSON from mnp.features.")
        info = json.loads(meta.read_text(encoding="utf-8-sig"))
        expected = {
            "schema": "mnp-features-v1",
            "dtype": "float32",
            "rows": NORMAL_COUNT,
            "shape": [NORMAL_COUNT, dim],
            "feature_dim": dim,
            "space_name": name,
            "runtime_sha256": runtime_digest,
            "feature_sha256": actual,
        }
        if not isinstance(info, dict) or info.get("smoke") is not False:
            raise ValueError(f"Expected a full extraction for {name}")
        for key, value in expected.items():
            if info.get(key) != value:
                raise ValueError(f"{name} sidecar mismatch for {key}")
    values = np.load(path, mmap_mode="r", allow_pickle=False)
    if values.shape != (NORMAL_COUNT, dim) or values.dtype != np.float32:
        raise ValueError(f"Invalid shape or dtype for {name}")
    return values, actual


def checked_matrix(root: Path, name: str, dim: int) -> tuple[np.ndarray, str]:
    return validated_matrix(feature_path(root, name), name, dim, RUNTIME_SHA256)


def load_b2_matrix(path: Path, runtime_digest: str) -> np.ndarray:
    """Read the full B2-NV source matrix before Table 2 or Table 3 row selection."""
    values, _ = validated_matrix(path, B2_NAME, 127, runtime_digest)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite B2-NV matrix")
    return values
