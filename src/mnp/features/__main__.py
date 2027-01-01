"""Build Table 1 matrices from fixed four-second waveforms."""

from __future__ import annotations

import argparse
import logging
import os
from importlib.metadata import PackageNotFoundError, version
from itertools import groupby
from pathlib import Path

import torch

from ..data import sha256
from ..roster import Record, load_runtime
from ..separation import _FILENAME, _SHA256
from ..weights import XLSR_HASHES
from .codec import ENCODEC_SHA256
from .pipeline import LAYOUT, NONVOCAL, VOCAL, Extraction, _packages, projection_indices, run
from .stems import small_stem_ids

LOG = logging.getLogger(__name__)


def check_files(directory: Path, rows: list[Record]) -> int:
    """Check exact relative names using directory listings without decoding audio."""
    count = 0
    for folder, group in groupby(rows, key=lambda r: r.path.rsplit("/", 1)[0]):
        with os.scandir(directory / folder) as stream:
            names = {entry.name for entry in stream if entry.is_file()}
        for row in group:
            if row.path.rsplit("/", 1)[1] not in names:
                raise FileNotFoundError(f"Missing input file {directory / row.path}")
            count += 1
    return count


def check_requirements(cfg: Extraction) -> None:
    """Check all selected backbones before any expensive extraction or allocation."""
    if not cfg.audio.is_dir():
        raise FileNotFoundError(f"Missing WAV directory {cfg.audio}")
    files = {}
    if "B6" in cfg.spaces:
        files.update({cfg.xlsr / name: digest for name, digest in XLSR_HASHES.items()})
    if "B5" in cfg.spaces:
        files[cfg.encodec] = ENCODEC_SHA256
    if cfg.demucs and (VOCAL | NONVOCAL).intersection(cfg.spaces):
        files[cfg.demucs / _FILENAME] = _SHA256
    for path, expected in files.items():
        if sha256(path) != expected:
            raise ValueError(f"SHA-256 mismatch for {path.name}")
        LOG.info("Verified %s", path.name)
    try:
        for package in _packages(cfg):
            version(package)
    except PackageNotFoundError as exc:
        raise ImportError(
            'Missing feature dependency. Run pip install -e ".[model,audio,features]"'
        ) from exc


def check_inputs(cfg: Extraction) -> None:
    """Read only metadata, filenames and hashes. No model construction or fitting."""
    raw = load_runtime(cfg.runtime, include_rejected="B6" in cfg.spaces)
    LOG.info("Verified runtime and found %d original WAVs", check_files(cfg.audio, raw))
    if "B6" in cfg.spaces:
        train, kept = projection_indices(raw)
        LOG.info("B6 pre-filter train rows %d, retained rows %d", len(train), len(kept))
    if cfg.small_stems_only:
        selected = small_stem_ids([r for r in raw if r.id >= 0])
        LOG.info("Verified %d distinct Table 3 no-vocals output IDs", len(selected))
    if cfg.vocals or cfg.no_vocals:
        normal = [r for r in raw if r.id >= 0]
        for root, codes in ((cfg.vocals, VOCAL), (cfg.no_vocals, NONVOCAL)):
            if root and codes.intersection(cfg.spaces):
                LOG.info("Found %d stems under %s", check_files(root, normal), root)
    LOG.info("Input checks passed. No audio was decoded or model loaded.")


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True, help="Paper runtime.csv")
    parser.add_argument("--audio", type=Path, required=True, help="Fixed 4 s, 16 kHz WAV tree")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--spaces", nargs="+", choices=tuple(LAYOUT), default=tuple(LAYOUT))
    parser.add_argument("--demucs", type=Path, help="Folder containing the HTDemucs checkpoint")
    parser.add_argument("--vocals", type=Path, help="Existing PCM16 vocals tree")
    parser.add_argument("--no-vocals", type=Path, help="Existing PCM16 no-vocals tree")
    parser.add_argument(
        "--save-no-vocals", type=Path, help="Optional no-vocals WAV output for reuse"
    )
    parser.add_argument(
        "--small-stems-only",
        action="store_true",
        help="Limit --save-no-vocals to the Table 3 union while computing all feature rows",
    )
    parser.add_argument("--encodec", type=Path, help="Local encodec_24khz-d7cc33bc.th file")
    parser.add_argument("--xlsr", type=Path, help="Pinned XLS-R-300M folder")
    parser.add_argument(
        "--b6-precision",
        choices=("auto", "fp16", "fp32"),
        default="auto",
        help="B6 XLS-R only. Auto uses fp16 on CUDA, fp32 on CPU.",
    )
    parser.add_argument(
        "--b6-raw-only",
        action="store_true",
        help="Stop B6 after the frozen encoder, before any scaler or PCA fitting",
    )
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--workers", type=int, default=0, help="CPU processes for B3 and B4")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Check dependencies, model digests, roster and WAV paths without fitting or extracting",
    )
    parser.add_argument(
        "--resume", action="store_true", help="Resume the same representation group and settings"
    )
    parser.add_argument(
        "--smoke", action="store_true", help="First four retained clips only. B6 stops before PCA."
    )
    return parser


def main() -> None:
    parser = make_parser()
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        flags = {k: v for k, v in vars(args).items() if k != "check_only"}
        config = Extraction(**{**flags, "spaces": tuple(args.spaces)})
        if config.device == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA requested but unavailable")
        check_requirements(config)
        if args.check_only:
            check_inputs(config)
            return
        run(config)
    except (ValueError, ImportError, OSError) as exc:
        parser.error(str(exc))
    if "B6" in config.spaces and (config.smoke or config.b6_raw_only):
        LOG.info("B6 stopped at the raw descriptors. No scaler or PCA was fitted.")
    LOG.info("Feature files are in %s", config.folder)


if __name__ == "__main__":
    main()
