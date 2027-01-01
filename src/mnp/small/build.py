"""Construct the nine verified split lists and optional MN-P inputs."""

from __future__ import annotations

import argparse
import logging

import numpy as np
import soundfile as sf
import torch
from tqdm import tqdm

from ..data import SEEDS, Row, read_audio, sha256
from ..matrices import load_b2_matrix
from ..residual import extract_b2
from ..roster import RUNTIME_SHA256, load_runtime
from ..separation import ResidualSeparator
from .splits import FULL_B2, rows_for, write_seed

LOG = logging.getLogger(__name__)


def _extract(rows: list[Row], args: argparse.Namespace) -> dict[int, np.ndarray]:
    """Compute each unique recording once, retaining only compact features in memory."""
    if args.demucs and not args.audio:
        raise ValueError("--demucs requires --audio")
    if args.save_no_vocals:
        if not args.demucs:
            raise ValueError("--save-no-vocals requires --demucs")
        args.save_no_vocals.mkdir(exist_ok=False, parents=True)
    separator = ResidualSeparator(args.demucs) if args.demucs else None
    values = {}
    for start in tqdm(range(0, len(rows), 4), desc="Pooled B2", mininterval=10):
        part = rows[start : start + 4]
        source = args.audio if separator else args.no_vocals
        waves = torch.from_numpy(np.stack([read_audio(source / r.path) for r in part])).to(
            args.device
        )
        residual = separator(waves) if separator else waves
        if args.save_no_vocals:
            for row, samples in zip(part, residual.cpu().numpy(), strict=True):
                target = args.save_no_vocals / row.path
                target.parent.mkdir(exist_ok=True, parents=True)
                with target.open("xb") as stream:
                    sf.write(stream, samples, 16000, subtype="PCM_16", format="WAV")
        pooled = extract_b2(residual).cpu().numpy()
        values.update({r.id: p for r, p in zip(part, pooled, strict=True)})
    return values


def build(args: argparse.Namespace) -> None:
    if args.output.exists():
        raise FileExistsError("Choose a new Table 3 input directory")
    if args.save_no_vocals and not args.demucs:
        raise ValueError("--save-no-vocals requires --demucs")
    if args.save_no_vocals and (
        args.save_no_vocals.resolve() == args.output.resolve()
        or args.output.resolve() in args.save_no_vocals.resolve().parents
    ):
        raise ValueError("--save-no-vocals must be outside the new input directory")
    if args.audio and not args.demucs:
        raise ValueError("--audio is only required for --demucs")
    runtime = load_runtime(args.runtime)
    rosters = {seed: rows_for(runtime, seed) for seed in SEEDS}
    del runtime
    source = "manifest"
    selected = {}
    if args.features:
        matrix = load_b2_matrix(args.features, RUNTIME_SHA256)
        source = "archive" if sha256(args.features) == FULL_B2 else "features"
        selected = {seed: matrix[[r.id for r in rows]] for seed, rows in rosters.items()}
    elif args.no_vocals or args.demucs:
        source = "demucs" if args.demucs else "no-vocals"
        unique = {r.id: r for rows in rosters.values() for r in rows}
        processed = _extract(list(unique.values()), args)
        selected = {
            seed: np.stack([processed[r.id] for r in rows]) for seed, rows in rosters.items()
        }
    args.output.mkdir(exist_ok=False, parents=True)
    for seed, rows in rosters.items():
        write_seed(args.output / str(seed), seed, rows, selected.get(seed), source)
        LOG.info("Verified seed %d: 2000 train, 1000 dev, 2000 test, source=%s", seed, source)
