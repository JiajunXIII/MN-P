"""Save no-vocals WAVs and verify their ordered byte digests on resume."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import soundfile as sf

from ..data import read_audio, sha256
from ..protocol import SEEDS
from ..roster import Record

SMALL_STEMS = 14_434


def small_stem_ids(rows: list[Record]) -> frozenset[int]:
    """Use the same verified rosters as the three Table 3 runs."""
    from ..small.splits import rows_for

    selected = frozenset(row.id for seed in SEEDS for row in rows_for(rows, seed))
    if len(selected) != SMALL_STEMS:
        raise ValueError("Unexpected number of distinct Table 3 stems")
    return selected


def _save(path: Path, wave: np.ndarray) -> None:
    if path.exists():
        if not np.array_equal(read_audio(path), wave):
            raise FileExistsError(f"Existing stem differs at {path}")
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("xb") as out:
        sf.write(out, wave, 16000, format="WAV", subtype="PCM_16")


class StemCache:
    """Follow every normal row, but save and hash only the requested subset."""

    def __init__(self, root: Path, rows: list[Record], *, small_only: bool) -> None:
        self.root = root.resolve()
        self.rows = rows
        self.selected = small_stem_ids(rows) if small_only else None
        self.digest = hashlib.sha256()
        self.count = 0
        self.next = 0

    def _record(self, row: Record, wave: np.ndarray | None) -> None:
        if self.selected is not None and row.id not in self.selected:
            return
        path = self.root / row.path
        if path.is_symlink() or not path.resolve().is_relative_to(self.root):
            raise ValueError("Residual output escapes the requested folder or is a symlink")
        if wave is not None:
            _save(path, wave)
        if not path.is_file():
            raise FileNotFoundError(f"Missing saved stem at row {row.id}: {path}")
        self.digest.update(f"{row.id}\0{row.path}\0{sha256(path)}\n".encode())
        self.count += 1

    def append(self, rows: list[Record], values: np.ndarray) -> None:
        if rows != self.rows[self.next : self.next + len(rows)] or len(rows) != len(values):
            raise ValueError("Saved stems must follow the feature rows in order")
        for row, wave in zip(rows, values, strict=True):
            self._record(row, wave)
        self.next += len(rows)

    def prefix(self, completed: int) -> dict[str, int | str]:
        if self.next != completed:
            raise ValueError("Saved stem cursor differs from the matrix cursor")
        expected = len(self.rows) if self.selected is None else len(self.selected)
        if completed == len(self.rows) and self.count != expected:
            raise ValueError("Incomplete set of saved stems")
        return {"stem_count": self.count, "stem_sha256": self.digest.hexdigest()}

    def restore(self, completed: int, state: dict[str, int | str]) -> None:
        """Rebuild the digest from disk without rewriting or regenerating stems."""
        if self.next or not 0 <= completed <= len(self.rows):
            raise ValueError("Invalid stem resume cursor")
        for i in range(completed):
            self._record(self.rows[i], None)
        self.next = completed
        if self.prefix(completed) != state:
            raise ValueError("Saved stem prefix differs from its recorded SHA-256")

    def verify_complete(self) -> None:
        """Re-read the entire selected set before publishing the matrix sidecars."""
        expected = self.prefix(len(self.rows))
        check = StemCache(self.root, self.rows, small_only=self.selected is not None)
        check.restore(len(self.rows), expected)
