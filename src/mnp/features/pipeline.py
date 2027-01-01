"""Stream each batch through the requested frontend(s) without retaining the corpus."""

from __future__ import annotations

import hashlib
import random
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from tqdm import tqdm

from ..data import read_audio, sha256
from ..protocol import SPACES
from ..residual import extract_b2
from ..roster import NORMAL_COUNT, SOURCE_COUNT, Record, load_runtime
from ..separation import ResidualSeparator
from ..weights import XLSR_REVISION
from .acoustics import Lfcc, phase_features
from .codec import ENCODEC_SHA256, Codec
from .crossband import crossband, relation
from .hierarchy import (
    COMPONENTS,
    IPCA_BATCH,
    RAW_DIM,
    TRAIN_ROWS,
    Hierarchy,
    fit_projection,
    projection_batches,
    resolve_precision,
)
from .stems import StemCache
from .storage import MatrixGroup, sidecar
from .world import World

LAYOUT = {code: (name, width) for code, name, width in SPACES}
VOCAL = frozenset(("B2-V", "B2-XV", "B4-V", "B4-XV"))
NONVOCAL = frozenset(("B2-NV", "B2-XV", "B4-NV", "B4-XV"))
RAW_NAME = "b6_xlsr_hierarchical_raw"


@dataclass(frozen=True)
class Extraction:
    runtime: Path
    audio: Path
    output: Path
    spaces: tuple[str, ...]
    device: str
    demucs: Path | None = None
    vocals: Path | None = None
    no_vocals: Path | None = None
    save_no_vocals: Path | None = None
    encodec: Path | None = None
    xlsr: Path | None = None
    workers: int = 0
    batch_size: int = 4
    smoke: bool = False
    resume: bool = False
    b6_precision: str = "auto"
    b6_raw_only: bool = False
    small_stems_only: bool = False

    def __post_init__(self) -> None:
        codes = set(self.spaces)
        if not codes or codes - set(LAYOUT) or len(codes) != len(self.spaces):
            raise ValueError("Select one or more distinct Table 1 representations")
        if self.workers < 0 or self.batch_size < 1:
            raise ValueError("Use a positive batch size and nonnegative worker count")
        if self.device not in ("cpu", "cuda"):
            raise ValueError("Use cpu or cuda")
        if "B6" not in codes and (self.b6_raw_only or self.b6_precision != "auto"):
            raise ValueError("Select B6 to configure the XLS-R pass")
        if "B6" in codes and self.xlsr is None:
            raise ValueError("B6 requires --xlsr DIR")
        if "B6" in codes:
            resolve_precision(self.device, self.b6_precision)
        if "B5" in codes and self.encodec is None:
            raise ValueError("B5 requires --encodec FILE")
        if self.demucs and (self.vocals or self.no_vocals):
            raise ValueError("Choose either HTDemucs or cached stems")
        if not self.demucs and (
            (codes & VOCAL and not self.vocals) or (codes & NONVOCAL and not self.no_vocals)
        ):
            raise ValueError("Specify --demucs or the required --vocals / --no-vocals stem caches")
        if self.save_no_vocals and (not self.demucs or not codes & NONVOCAL):
            raise ValueError("--save-no-vocals requires --demucs and a no-vocals representation")
        if self.small_stems_only and (not self.save_no_vocals or self.smoke):
            raise ValueError("--small-stems-only requires --save-no-vocals and a full runtime")
        paths = [
            p.resolve()
            for p in (self.audio, self.vocals, self.no_vocals, self.save_no_vocals, self.output)
            if p is not None
        ]
        if len(set(paths)) != len(paths):
            raise ValueError("Use distinct directory roots for audio, stems and feature outputs")

    @property
    def folder(self) -> Path:
        return self.output / "smoke" if self.smoke else self.output

    def binding(self, stems: bool = False) -> str:
        """Do not mix local cache roots or publish private paths in completion metadata."""
        roots = [self.audio]
        if stems:
            roots.extend((self.vocals, self.no_vocals, self.save_no_vocals))
        names = [str(path.resolve()) if path else "" for path in roots]
        return hashlib.sha256("\n".join(names).encode("utf8")).hexdigest()


def _load(root: Path, rows: list[Record]) -> np.ndarray:
    return np.stack([read_audio(root / r.path) for r in rows])


def _cpu_features(
    codes: tuple[str, ...],
    x: np.ndarray,
    v: np.ndarray | None,
    n: np.ndarray | None,
) -> dict[str, np.ndarray]:
    """Compute the phase branch and reuse each expensive WORLD decomposition."""
    result = {}
    if "B3" in codes:
        result["B3"] = phase_features(x)
    if "B4" in codes or "B4-XV" in codes:
        original = World.analyze(x)
        if "B4" in codes:
            result["B4"] = original.pooled()
    if "B4-V" in codes or "B4-XV" in codes:
        voice = World.analyze(v)
        if "B4-V" in codes:
            result["B4-V"] = voice.pooled()
    if "B4-NV" in codes or "B4-XV" in codes:
        residue = World.analyze(n)
        if "B4-NV" in codes:
            result["B4-NV"] = residue.pooled()
    if "B4-XV" in codes:
        result["B4-XV"] = original.relation(voice, residue, x - (v + n))
    return result


def _cpu_group(
    codes: tuple[str, ...],
    x: np.ndarray,
    v: np.ndarray | None,
    n: np.ndarray | None,
    executor: ProcessPoolExecutor | None,
) -> dict[str, np.ndarray]:
    if not any(code.startswith(("B3", "B4")) for code in codes):
        return {}
    voices = v if v is not None else [None] * len(x)
    residuals = n if n is not None else [None] * len(x)
    mapper = executor.map if executor else map
    results = list(mapper(_cpu_features, [codes] * len(x), x, voices, residuals))
    return {code: np.stack([item[code] for item in results]) for code in results[0]}


class Batch:
    """Compute pooled views together so HTDemucs only runs once per waveform."""

    def __init__(self, cfg: Extraction, codes: tuple[str, ...], stems: StemCache | None) -> None:
        self.cfg = cfg
        self.codes = codes
        self.stems = stems
        self.lfcc = Lfcc(cfg.device) if "B1" in codes else None
        self.need_v = bool(VOCAL.intersection(codes))
        self.need_n = bool(NONVOCAL.intersection(codes))
        separate = cfg.demucs and (self.need_v or self.need_n)
        self.separator = ResidualSeparator(cfg.demucs) if separate else None

    def _stems(self, rows: list[Record], waves: Tensor) -> tuple[Tensor | None, Tensor | None]:
        if self.separator is not None:
            v, n = self.separator.both(waves)
            if self.stems:
                self.stems.append(rows, n.cpu().numpy())
            return v, n

        def read(path: Path | None, needed: bool) -> Tensor | None:
            if not needed:
                return None
            if path is None:
                raise ValueError("Missing input stem directory")
            return torch.from_numpy(_load(path, rows)).to(self.cfg.device)

        return read(self.cfg.vocals, self.need_v), read(self.cfg.no_vocals, self.need_n)

    @torch.no_grad()
    def __call__(
        self, rows: list[Record], pool: ProcessPoolExecutor | None
    ) -> dict[str, np.ndarray]:
        x = _load(self.cfg.audio, rows)
        waves = torch.from_numpy(x).to(self.cfg.device)
        v, n = self._stems(rows, waves)
        result = _cpu_group(
            self.codes,
            x,
            v.cpu().numpy() if v is not None else None,
            n.cpu().numpy() if n is not None else None,
            pool,
        )
        if self.lfcc is not None:
            result["B1"] = self.lfcc(waves)
        if "B2-CB" in self.codes:
            result["B2-CB"] = crossband(waves).cpu().numpy()
        if "B2-V" in self.codes:
            result["B2-V"] = extract_b2(v).cpu().numpy()
        if "B2-NV" in self.codes:
            result["B2-NV"] = extract_b2(n).cpu().numpy()
        if "B2-XV" in self.codes:
            result["B2-XV"] = relation(waves, v, n).cpu().numpy()
        return {LAYOUT[k][0]: value for k, value in result.items()}


def _batches(
    group: MatrixGroup, rows: list[Record], batch: int, label: str
) -> Iterator[list[Record]]:
    """Keep progress at complete batch boundaries, roughly every 128 rows."""
    if group.next < len(rows) and group.next % batch:
        raise ValueError("Resume cursor is not at a batch boundary")
    with tqdm(total=len(rows), initial=group.next, desc=label, mininterval=10, disable=None) as bar:
        while group.next < len(rows):
            start = group.next
            part = rows[start : start + batch]
            yield part
            if group.next != start + len(part):
                raise RuntimeError("Batch output count differs from the input roster")
            if group.next // 128 != start // 128:
                group.commit()
            bar.update(len(part))
    group.finish()


def _pooled(cfg: Extraction, rows: list[Record], metadata: dict) -> None:
    codes = tuple(code for code in cfg.spaces if code not in ("B5", "B6"))
    if not codes:
        return
    stems = None
    if cfg.save_no_vocals:
        stems = StemCache(cfg.save_no_vocals, rows, small_only=cfg.small_stems_only)
    info = {
        **metadata,
        "uses_demucs": bool(cfg.demucs),
        "save_no_vocals": bool(cfg.save_no_vocals),
        "small_stems_only": cfg.small_stems_only,
    }
    group = MatrixGroup(
        cfg.folder,
        dict(LAYOUT[c] for c in codes),
        len(rows),
        info,
        resume=cfg.resume,
        source_binding=cfg.binding(stems=True),
        stems=stems,
    )
    if group.complete:
        return
    batch = Batch(cfg, codes, stems)
    context = (
        ProcessPoolExecutor(cfg.workers, mp_context=get_context("spawn"))
        if cfg.workers
        else nullcontext()
    )
    with context as pool:
        for part in _batches(group, rows, cfg.batch_size, "B1–B4"):
            group.append(batch(part, pool), commit=False)


def _codec(cfg: Extraction, rows: list[Record], metadata: dict) -> None:
    name, width = LAYOUT["B5"]
    group = MatrixGroup(
        cfg.folder,
        {name: width},
        len(rows),
        {**metadata, "encoder_sha256": ENCODEC_SHA256},
        resume=cfg.resume,
        source_binding=cfg.binding(),
    )
    if group.complete:
        return
    if cfg.encodec is None:
        raise ValueError("Missing EnCodec model")
    model = Codec(cfg.encodec, cfg.device)
    for part in _batches(group, rows, cfg.batch_size, "EnCodec"):
        waves = torch.from_numpy(_load(cfg.audio, part)).to(cfg.device)
        group.append({name: model(waves)}, commit=False)


def projection_indices(rows: list[Record]) -> tuple[np.ndarray, np.ndarray]:
    """Training uses all pre-filter train rows. Output keeps only normal rows."""
    train = np.array([i for i, row in enumerate(rows) if row.split == "train"], dtype=np.int64)
    kept = np.array([i for i, row in enumerate(rows) if row.id >= 0], dtype=np.int64)
    if any(row.source_row != i for i, row in enumerate(rows)) or any(
        rows[i].id != j for j, i in enumerate(kept)
    ):
        raise ValueError("Incorrect pre-filter or retained order for B6")
    return train, kept


def _hierarchy(cfg: Extraction, rows: list[Record], metadata: dict) -> None:
    root = cfg.folder / "_state"
    if cfg.xlsr is None:
        raise ValueError("Missing XLS-R model")
    precision = resolve_precision(cfg.device, cfg.b6_precision)
    info = {**metadata, "b6_precision": precision, "xlsr_revision": XLSR_REVISION}
    raw = MatrixGroup(
        root, {RAW_NAME: RAW_DIM}, len(rows), info, resume=cfg.resume, source_binding=cfg.binding()
    )
    if not raw.complete:
        model = Hierarchy(cfg.xlsr, cfg.device, precision)
        for part in _batches(raw, rows, cfg.batch_size, "B6 raw"):
            waves = torch.from_numpy(_load(cfg.audio, part)).to(cfg.device)
            raw.append({RAW_NAME: model(waves)}, commit=False)
        del model
    if cfg.smoke or cfg.b6_raw_only:
        return
    train, kept = projection_indices(rows)
    if (len(rows), len(train), len(kept)) != (SOURCE_COUNT, TRAIN_ROWS, NORMAL_COUNT):
        raise ValueError("Unexpected B6 roster. Check the pre-filter training population.")
    matrix = raw.arrays[RAW_NAME]
    digest = sidecar(raw.paths[RAW_NAME])["feature_sha256"]
    name, width = LAYOUT["B6"]
    info.update(
        train_rows=len(train), raw_sha256=digest, components=COMPONENTS, pca_batch_size=IPCA_BATCH
    )
    checkpoint = root / "projection.npz"
    output = MatrixGroup(
        cfg.folder,
        {name: width},
        len(kept),
        info,
        resume=cfg.resume,
        source_binding=cfg.binding(),
        projection=checkpoint,
    )
    if output.complete:
        return
    scaler, pca = fit_projection(
        matrix, train, checkpoint, digest, resume=cfg.resume, frozen_sha256=output.projection_sha256
    )
    output.lock_projection()
    # Transform the pre-filter batches before retaining eligible rows.
    for start, end, indices in projection_batches(len(matrix), kept, IPCA_BATCH, output.next):
        projected = pca.transform(scaler.transform(np.asarray(matrix[start:end], dtype=np.float32)))
        output.append({name: projected[indices].astype(np.float32)})
    output.finish()


def run(cfg: Extraction) -> None:
    """Build matrices in normal row order. B6 alone needs all pre-filter recordings."""
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    random.seed(3407)
    torch.manual_seed(3407)
    torch.cuda.manual_seed_all(3407)
    np.random.seed(3407)
    raw = load_runtime(cfg.runtime, include_rejected=("B6" in cfg.spaces and not cfg.smoke))
    rows = [row for row in raw if row.id >= 0]
    if cfg.smoke:
        raw = rows = rows[:4]
    metadata = {
        "schema": "mnp-features-v1",
        "runtime_sha256": sha256(cfg.runtime),
        "smoke": cfg.smoke,
        "batch_size": cfg.batch_size,
        "device": cfg.device,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "versions": {name: version(name) for name in _packages(cfg)},
    }
    _pooled(cfg, rows, metadata)
    if "B5" in cfg.spaces:
        _codec(cfg, rows, metadata)
    if "B6" in cfg.spaces:
        _hierarchy(cfg, raw, metadata)


def _packages(cfg: Extraction) -> list[str]:
    packages = ["soundfile"]
    if "B1" in cfg.spaces or "B5" in cfg.spaces or cfg.demucs:
        packages.append("torchaudio")
    if cfg.demucs:
        packages.extend(("demucs", "julius"))
    if "B3" in cfg.spaces:
        packages.append("scipy")
    if any(c.startswith("B4") for c in cfg.spaces):
        packages.append("pyworld")
    if "B5" in cfg.spaces:
        packages.append("encodec")
    if "B6" in cfg.spaces:
        packages.extend(("scikit-learn", "transformers", "scipy"))
    return packages
