"""Portable, ordered corpus metadata for the three experiments."""

from __future__ import annotations

import csv
import hashlib
import io
from collections.abc import Iterable
from dataclasses import dataclass, fields
from operator import attrgetter
from pathlib import Path

from .data import Row, sha256
from .protocol import RUNTIME_SHA256

SOURCE_COUNT = 519_876
NORMAL_COUNT = 519_141


@dataclass(frozen=True, slots=True)
class Record:
    """A source_row precedes energy filtering. Only retained recordings get an id."""

    id: int
    path: str
    split: str
    label: int
    bucket: str
    dataset: str
    domain: str
    source: str
    source_row: int
    speaker: str

    def as_row(self) -> Row:
        return Row(self.id, self.path, self.split, self.label, self.bucket)


COLUMNS = tuple(f.name for f in fields(Record))


def write_runtime(destination: Path, rows: Iterable[Record]) -> str:
    """Verify the 49 MB serialized index before exclusively creating the requested CSV."""
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    with io.StringIO(newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(COLUMNS)
        writer.writerows(map(attrgetter(*COLUMNS), rows))
        payload = stream.getvalue().encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    if digest != RUNTIME_SHA256:
        raise ValueError(
            f"Roster does not match the paper. Generated SHA-256 {digest}. "
            "Check the official file order, file versions and energy exclusions."
        )
    destination.parent.mkdir(exist_ok=True, parents=True)
    with destination.open("xb") as handle:
        handle.write(payload)
    return digest


def load_runtime(path: Path, *, include_rejected: bool = False) -> list[Record]:
    """Require the exact paper rows, split assignments, labels, paths and ordering."""
    if sha256(path) != RUNTIME_SHA256:
        raise ValueError("runtime.csv SHA-256 mismatch. Check official labels and exclusion policy")
    rows = []
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        if tuple(next(reader)) != COLUMNS:
            raise ValueError("Unexpected runtime header")
        for i, (
            idx,
            name,
            split,
            label,
            bucket,
            dataset,
            domain,
            source,
            original,
            speaker,
        ) in enumerate(reader):
            if int(original) != i:
                raise ValueError("Non-contiguous source rows")
            if int(idx) >= 0 or include_rejected:
                rows.append(
                    Record(
                        int(idx),
                        name,
                        split,
                        int(label),
                        bucket,
                        dataset,
                        domain,
                        source,
                        i,
                        speaker,
                    )
                )
    if len(rows) != (SOURCE_COUNT if include_rejected else NORMAL_COUNT):
        raise ValueError("Incomplete runtime")
    return rows
