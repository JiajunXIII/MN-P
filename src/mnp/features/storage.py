"""Write aligned NumPy matrices and verify completed prefixes on resume."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..data import sha256
from .stems import StemCache


def _record(path: Path, payload: dict[str, Any]) -> None:
    pending = path.with_suffix(".tmp")
    pending.write_text(
        json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    pending.replace(path)


def sidecar(path: Path) -> dict[str, Any]:
    return json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))


def _validate(name: str, values: np.ndarray, width: int) -> None:
    if values.dtype != np.float32 or values.ndim != 2 or values.shape[1] != width:
        raise ValueError(f"Expected float32 {name} with {width} columns")
    if name == "b2_crossband":
        region = values[:, 127:]
        # An undefined speech-vs-background contrast is imputed later using train only.
        valid = np.isfinite(region).all(1) | np.isnan(region).all(1)
        if not valid.all() or not np.isfinite(values[:, :127]).all():
            raise ValueError("Invalid B2-CB core or partially missing region")
    elif not np.isfinite(values).all():
        raise ValueError(f"Unexpected non-finite values in {name}")


class MatrixGroup:
    """Commit progress jointly. A .json sidecar denotes a complete matrix."""

    def __init__(
        self,
        directory: Path,
        widths: dict[str, int],
        rows: int,
        meta: dict[str, Any],
        *,
        resume: bool,
        source_binding: str = "",
        stems: StemCache | None = None,
        projection: Path | None = None,
    ) -> None:
        if rows < 1 or not widths or min(widths.values()) < 1:
            raise ValueError("A feature group must have positive dimensions")
        if any(not k.isidentifier() for k in widths):
            raise ValueError("Invalid feature group name")
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self.widths = dict(widths)
        self.rows = rows
        self.info = {**meta, "rows": rows, "widths": dict(widths)}
        self.source_binding = source_binding
        self.stems = stems
        self.projection = projection
        self.projection_sha256: str | None = None
        self.paths = {k: directory / f"{k}.npy" for k in widths}
        self.arrays: dict[str, np.memmap] = {}
        self.digests = {k: hashlib.sha256() for k in widths}
        self.next = 0
        self.complete = False
        group = hashlib.sha256(json.dumps(sorted(widths)).encode()).hexdigest()[:16]
        self.progress = directory / "_state" / f"progress-{group}.json"
        self.progress.parent.mkdir(exist_ok=True)
        if resume and self.progress.exists():
            self._restore()
        else:
            self._create()

    def _create(self) -> None:
        for path in self.paths.values():
            if any(
                f.exists() or f.is_symlink()
                for f in (path, path.with_suffix(".json"), self.progress)
            ):
                raise FileExistsError(
                    f"Existing feature group at {path}. Use --resume or a new folder."
                )
        for key, path in self.paths.items():
            # Reserve each destination exclusively. The final sidecar is the completion signal.
            with path.open("xb") as stream:
                header = {
                    "descr": np.dtype(np.float32).str,
                    "fortran_order": False,
                    "shape": (self.rows, self.widths[key]),
                }
                np.lib.format.write_array_header_1_0(stream, header)
                stream.truncate(stream.tell() + self.rows * self.widths[key] * 4)
            self.arrays[key] = np.load(path, mmap_mode="r+", allow_pickle=False)
        self._save()

    def _save(self) -> None:
        values = {key: value.hexdigest() for key, value in self.digests.items()}
        _record(
            self.progress,
            {
                "config": self.info,
                "next": self.next,
                "prefix": values,
                "source_binding": self.source_binding,
                "stems": self.stems.prefix(self.next) if self.stems else None,
                "projection_sha256": self.projection_sha256,
            },
        )

    def _projection_digest(self) -> str:
        path = self.projection
        if path is None or path.is_symlink() or not path.is_file():
            raise ValueError("Missing or invalid B6 projection checkpoint")
        return sha256(path)

    def lock_projection(self) -> None:
        """Bind projected rows to one exact fitted transform before the first append."""
        digest = self._projection_digest()
        if self.projection_sha256 is None and self.next == 0:
            self.projection_sha256 = digest
            self._save()
        if self.projection_sha256 != digest:
            raise ValueError("B6 projection checkpoint SHA-256 changed")

    def _restore(self) -> None:
        state = json.loads(self.progress.read_text(encoding="utf8"))
        self.next = int(state["next"])
        if (
            self.info != state["config"]
            or not 0 <= self.next <= self.rows
            or self.source_binding != state.get("source_binding", "")
        ):
            raise ValueError("Feature configuration changed or invalid resume cursor")
        self.projection_sha256 = state.get("projection_sha256")
        if self.projection_sha256 is not None:
            self.lock_projection()
        elif self.projection is not None and self.next:
            raise ValueError("Cannot resume projected rows without their projection SHA-256")
        if self.stems:
            self.stems.restore(self.next, state.get("stems", {}))
        elif state.get("stems") is not None:
            raise ValueError("Missing saved stem configuration")
        for key, path in self.paths.items():
            if path.is_symlink() or path.with_suffix(".json").is_symlink():
                raise ValueError("Unexpected symlink in feature output")
            matrix = np.load(
                path, mmap_mode="r" if self.next == self.rows else "r+", allow_pickle=False
            )
            if matrix.shape != (self.rows, self.widths[key]) or matrix.dtype != np.float32:
                raise ValueError(f"Invalid shape or dtype for {key}")
            if (
                not matrix.flags.c_contiguous
                or matrix.offset + matrix.nbytes != path.stat().st_size
            ):
                raise ValueError(f"Invalid row layout or file length for {key}")
            if self.next < self.rows and path.with_suffix(".json").exists():
                raise ValueError("Conflicting completed and partial matrices")
            self.digests[key].update(matrix[: self.next])
            if self.digests[key].hexdigest() != state["prefix"][key]:
                raise ValueError(f"Completed prefix of {key} changed")
            self.arrays[key] = matrix
        if self.next == self.rows:
            self.finish()

    def append(self, batch: dict[str, np.ndarray], *, commit: bool = True) -> None:
        if self.projection is not None and self.projection_sha256 is None:
            raise ValueError("Lock the B6 projection before appending rows")
        if set(batch) != set(self.widths):
            raise ValueError("Features in the batch do not match the requested group")
        for name, values in batch.items():
            _validate(name, values, self.widths[name])
        counts = {len(a) for a in batch.values()}
        if len(counts) != 1:
            raise ValueError("Feature batches do not have equal length")
        end = self.next + counts.pop()
        if end <= self.next or end > self.rows:
            raise ValueError("Empty or out-of-range feature batch")
        if self.stems:
            self.stems.prefix(end)
        for key, values in batch.items():
            self.arrays[key][self.next : end] = values
            self.digests[key].update(self.arrays[key][self.next : end])
        self.next = end
        if commit:
            self.commit()

    def commit(self) -> None:
        for matrix in self.arrays.values():
            matrix.flush()
        self._save()

    def finish(self) -> None:
        if self.complete:
            return
        if self.next != self.rows:
            raise ValueError("Missing rows, refusing to finalize a partial matrix")
        if self.projection is not None:
            self.lock_projection()
        if any(x.flags.writeable for x in self.arrays.values()):
            if self.stems:
                self.stems.verify_complete()
            self.commit()
        for name, path in self.paths.items():
            digest = sha256(path)
            info = {k: v for k, v in self.info.items() if k != "widths"}
            if self.stems:
                info.update(self.stems.prefix(self.next))
            if self.projection_sha256:
                info["projection_sha256"] = self.projection_sha256
            info.update(
                space_name=name,
                dtype="float32",
                feature_dim=self.widths[name],
                shape=[self.rows, self.widths[name]],
                feature_sha256=digest,
            )
            if path.with_suffix(".json").exists():
                if sidecar(path) != info:
                    raise ValueError("Existing completion metadata differs from the matrix")
            else:
                _record(path.with_suffix(".json"), info)
        self.complete = True
