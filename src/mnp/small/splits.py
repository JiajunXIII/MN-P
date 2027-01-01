"""Reconstruct the Table 3 mixed-run rosters in their archived order."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..ablation import MANIFEST_HASH
from ..data import SEEDS, Row, check_b2, read_rows, sha256
from ..protocol import SMALL_ROSTER_HASH as ROSTER_HASH
from ..roster import NORMAL_COUNT, Record
from ..splits import stratum

SIZES = (("train", 2000), ("dev", 1000), ("test", 2000))
SPLIT_DIGESTS = {
    3407: (
        "153ff624dc5fa506235a31a356b69cbc3f7c031bcb03efeb9af3c5598ab49f4d",
        "8b5ca31f22f04eb18ae9365f113015a5ca3c51d6c1b64b24397cc082f74c2db8",
        "2e4f34d1335901fe5d29c4c9eecdb63208b5f16a4e9ea7111a7b7bb1ab7e31a4",
    ),
    3411: (
        "b38f552c24d40b14408ce3d8558e190919c05f627f3f60784c3d4b6c1ae096be",
        "3eea7228a3e1e0d068cf5960f0f11778b8ffcf42b9993973ca2897b7371119a3",
        "4074419692adda87cb4f082ec42afefad882e359fdb3211116edc3417b608bf5",
    ),
    3417: (
        "522682b93bae0799669c9808ddf9d4ff94691dcb939dce6f00d3399f1ef5eaa6",
        "956485086b62bd3c08f20aa8fa9edd202afc5dc3d9ee7eea1e915aaeb4ff8801",
        "5bc7e95cf7b3c49fec66ff0665d92bfa9a1556e4f1d4c3a9a688ec99a04a5ff2",
    ),
}
B2_HASH = {
    3407: "f6aa9179ca92d3ce41464aff27894a3da9423554e125621387af18d3bd5bb1bf",
    3411: "81a937a877868d15c1261a6508d9d443128e3fe66ce3ae3830a2a8b559db2e52",
    3417: "f2e15e45c5f6647e4ed4b9229a382f3fb9e69768d0f7e0918539f687dcb640a0",
}
FULL_B2 = "44bdc7eea436e2d75bf3565d0a3214d11b2fc4fa1f1019e5edc40246d3375615"


def _group(row: Record) -> int:
    if row.split in ("train", "dev"):
        return {"vocoder": 0, "codec": 2}[row.domain] + row.label
    return stratum(row)


def _draw(groups: list[list[int]], size: int, rng: np.random.Generator) -> np.ndarray:
    base, remainder = divmod(size, len(groups))
    sampled = []
    for i, pool in enumerate(groups):
        count = base + int(i < remainder)
        if count > len(pool):
            raise ValueError("Insufficient rows for Table 3 stratification")
        sampled.append(rng.choice(np.asarray(pool, dtype=np.int64), size=count, replace=False))
    return np.sort(np.concatenate(sampled))


def _serialize(rows: list[Row]) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(("id", "path", "split", "label", "bucket"))
    writer.writerows((r.id, r.path, r.split, r.label, r.bucket) for r in rows)
    return buf.getvalue().encode("utf-8")


def verify_rows(rows: list[Row], seed: int) -> None:
    """Bind all nine split fingerprints to the recovered MN-S training records."""
    if seed not in SEEDS or len(rows) != sum(n for _, n in SIZES):
        raise ValueError("Expected a complete Table 3 roster and a published seed")
    for (split, n), digest in zip(SIZES, SPLIT_DIGESTS[seed], strict=True):
        ids = np.asarray([r.id for r in rows if r.split == split], dtype="<i8")
        if len(ids) != n or hashlib.sha256(ids.tobytes()).hexdigest() != digest:
            raise ValueError(f"{seed} {split} row order differs from the original run")
    if hashlib.sha256(_serialize(rows)).hexdigest() != ROSTER_HASH[seed]:
        raise ValueError("The paths or labels differ from the small experiment")
    if (
        hashlib.sha256(_serialize([r for r in rows if r.split == "test"])).hexdigest()
        != MANIFEST_HASH[seed]
    ):
        raise ValueError("The held-out portion differs from the archived MN-S test file")


def rows_for(runtime: list[Record], seed: int) -> list[Row]:
    """Draw train, dev, then test with one generator per seed."""
    if len(runtime) != NORMAL_COUNT:
        raise ValueError("Expected the complete normal-energy runtime")
    pools = {k: [[] for _ in range(9 if k == "test" else 4)] for k, _ in SIZES}
    for index, row in enumerate(runtime):
        if row.id != index:
            raise ValueError("Runtime IDs must index the normal feature matrix directly")
        pools[row.split][_group(row)].append(index)
    rng = np.random.default_rng(seed)
    selected = np.concatenate([_draw(pools[k], n, rng) for k, n in SIZES])
    rows = [runtime[i].as_row() for i in selected]
    verify_rows(rows, seed)
    return rows


def subset(rows: list[Row], split: str, smoke: bool) -> list[int]:
    idx = [i for i, r in enumerate(rows) if r.split == split]
    if smoke:
        return sorted(i for label in (0, 1) for i in [j for j in idx if rows[j].label == label][:8])
    return idx


@dataclass(frozen=True)
class SmallInputs:
    rows: list[Row]
    b2: np.ndarray | None
    feature_hash: str

    @classmethod
    def load(cls, root: Path, seed: int, needs_b2: bool) -> SmallInputs:
        directory = root / str(seed)
        path = directory / "manifest.csv"
        if seed not in SEEDS or sha256(path) != ROSTER_HASH[seed]:
            raise ValueError("Incorrect Table 3 manifest or seed")
        rows = read_rows(path)
        verify_rows(rows, seed)
        if not needs_b2:
            return cls(rows, None, "")
        file = directory / "b2.npy"
        info = directory / "inputs.json"
        if not file.is_file() or not info.is_file():
            raise ValueError(
                "MN-P needs Table 3 pooled features. Build with --features, --no-vocals or --demucs."
            )
        meta = json.loads(info.read_text(encoding="utf8"))
        digest = sha256(file)
        if (
            meta.get("manifest.csv") != ROSTER_HASH[seed]
            or meta.get("b2.npy") != digest
            or meta.get("seed") != seed
            or meta.get("source") not in ("archive", "features", "no-vocals", "demucs")
        ):
            raise ValueError("Pooled features differ from the selected Table 3 bundle")
        if meta["source"] == "archive" and digest != B2_HASH[seed]:
            raise ValueError("Archived small-split B2 hash mismatch")
        b2 = np.load(file, allow_pickle=False)
        check_b2(b2)
        if len(b2) != len(rows):
            raise ValueError("Incorrect number of pooled rows")
        return cls(rows, b2, digest)


def write_seed(
    directory: Path, seed: int, rows: list[Row], matrix: np.ndarray | None, source: str
) -> None:
    verify_rows(rows, seed)
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "manifest.csv").write_bytes(_serialize(rows))
    info = {"manifest.csv": ROSTER_HASH[seed], "seed": seed, "source": source}
    if matrix is not None:
        check_b2(matrix)
        if len(matrix) != len(rows):
            raise ValueError("Feature rows and manifest differ")
        path = directory / "b2.npy"
        np.save(path, matrix, allow_pickle=False)
        digest = sha256(path)
        if source == "archive" and digest != B2_HASH[seed]:
            raise ValueError("Archived B2 selection failed")
        info["b2.npy"] = digest
    (directory / "inputs.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf8", newline="\n"
    )
