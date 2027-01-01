"""Rebuild selected four-second WAVs from official corpora or audit a local tree."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from collections import defaultdict
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path, PurePosixPath

import numpy as np
import soundfile as sf
from tqdm import tqdm

from .data import CU, PAPER_FILES, Row, read_rows, sha256
from .separation import prepare_audio

LOG = logging.getLogger(__name__)
ASV_PROTOCOLS = {
    "train": "ASVspoof2019.LA.cm.train.trn.txt",
    "dev": "ASVspoof2019.LA.cm.dev.trl.txt",
    "eval": "ASVspoof2019.LA.cm.eval.trl.txt",
}
CODEC_TEST = {
    **{f"C{i}": "codec_seen_eval" for i in range(1, 7)},
    "C7": CU,
    "A1": "codec_alm_eval",
    "A2": "codec_alm_eval",
}
# Signed little-endian PCM16 in manifest order, excluding container headers.
PCM_SHA256 = {
    "train": "0a675f1dc35411de0c298280611dc89d3ffa722c90fdbbef3f0ff66342fcae01",
    "dev": "9743b782e0738536557884fe74c12db6b43697519c880f7986c8878a2150a7f0",
    "test": "fbfc35a7ef04885940ef88ccbf1ae4f557f6c226ce12690fd12f91c90e7ebb53",
}


def _inside(root: Path, relative: str) -> Path:
    """Reject unsafe manifest paths, symlinks or junctions outside the chosen root."""
    target = root / relative
    if not target.resolve().is_relative_to(root):
        raise ValueError(f"Path outside the selected directory: {relative}")
    return target


def _subset(row: Row) -> tuple[str, str]:
    parts = PurePosixPath(row.path).parts
    corpus, split = parts[0], row.split
    if corpus == "asvspoof2019_la":
        subset = "eval" if split == "test" else split
        expected = "vocoder_eval" if split == "test" else "train_dev"
        if len(parts) == 3 and parts[1] == subset and row.bucket == expected:
            return corpus, subset
    if corpus == "codecfake" and len(parts) >= 3 and parts[1] == split:
        if split in ("train", "dev") and len(parts) == 3:
            return corpus, split
        if split == "test" and len(parts) == 4 and CODEC_TEST.get(parts[2]) == row.bucket:
            return corpus, parts[2]
    raise ValueError(f"Invalid path for {split} at ID {row.id}")


def _entries(root: Path, corpus: str, subset: str) -> Iterator[tuple[str, str, int]]:
    """Yield the processed stem, original relative path and MN-P binary label."""
    asv = corpus == "asvspoof2019_la"
    if asv:
        index = "ASVspoof2019_LA_cm_protocols/" + ASV_PROTOCOLS[subset]
        folder = f"ASVspoof2019_LA_{subset}/flac"
    else:
        index = f"label/{subset}.txt"
        folder = f"test/{subset}" if subset in CODEC_TEST else subset
    with _inside(root, index).open(encoding="utf-8-sig") as stream:
        for lineno, line in enumerate(stream, 1):
            columns = line.split()
            if not columns:
                continue
            if len(columns) != (5 if asv else 3):
                raise ValueError(f"Invalid field count in {index} line {lineno}")
            name = f"{columns[1]}.flac" if asv else columns[0]
            if "/" in name or "\\" in name or ":" in name or not Path(name).suffix:
                raise ValueError(f"Invalid filename in {index} line {lineno}")
            label = columns[4] if asv else columns[1]
            classes = ("bonafide", "spoof") if asv else ("real", "fake")
            if label not in classes:
                raise ValueError(f"Unexpected class in {index} line {lineno}")
            yield Path(name).stem, f"{folder}/{name}", classes.index(label)


def _sources(rows: list[Row], args: argparse.Namespace) -> dict[int, Path]:
    """Cross-check selected labels and filenames before writing any output."""
    groups: dict[tuple[str, str], dict[str, Row]] = defaultdict(dict)
    for row in rows:
        groups[_subset(row)][PurePosixPath(row.path).stem] = row
    sources = {}
    for (corpus, subset), wanted in groups.items():
        root = args.asvspoof_la if corpus == "asvspoof2019_la" else args.codecfake
        if root is None:
            raise ValueError(f"Missing raw root for {corpus}. To audit existing WAVs use --check")
        root = root.resolve()
        for stem, relative, label in _entries(root, corpus, subset):
            if stem not in wanted:
                continue
            row = wanted[stem]
            if row.id in sources or row.label != label:
                raise ValueError(f"Duplicate source or label mismatch at ID {row.id}")
            sources[row.id] = _inside(root, relative)
    if len(sources) != len(rows):
        first = next(row for row in rows if row.id not in sources)
        raise ValueError(f"No official metadata for ID {first.id}")
    return sources


def _energy(samples: np.ndarray) -> tuple[float, float]:
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    peak = float(np.abs(samples).max())
    if not np.isfinite([rms, peak]).all() or rms < 0.01 or peak < 0.03:
        raise ValueError(f"Audio below the paper energy thresholds (RMS {rms}, peak {peak})")
    return rms, peak


def _make_wav(source: Path, output: Path) -> None:
    signal = prepare_audio(source)[0].numpy()
    _energy(signal)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation protects previously processed audio, even on a concurrent run.
    with output.open("xb") as stream:
        sf.write(stream, signal, 16_000, format="WAV", subtype="PCM_16")


def _read_pcm(path: Path) -> tuple[bytes, float, float]:
    with sf.SoundFile(str(path)) as reader:
        if (reader.format, reader.subtype, reader.channels, reader.samplerate, len(reader)) != (
            "WAV",
            "PCM_16",
            1,
            16_000,
            64_000,
        ):
            raise ValueError("Expected a mono 16-bit PCM WAV, 64000 frames at 16 kHz")
        pcm = reader.read(dtype="int16")
    if pcm.shape != (64_000,):
        raise ValueError("Truncated WAV file")
    rms, peak = _energy(pcm.astype(np.float32) / 32768.0)
    return pcm.astype("<i2", copy=False).tobytes(), rms, peak


@dataclass(frozen=True)
class Checked:
    id: int
    written: bool
    data: bytes = b""
    rms: float = 0.0
    peak: float = 0.0
    error: str | None = None


def _check_row(row: Row, audio: Path, sources: dict[int, Path] | None) -> Checked:
    target = _inside(audio, row.path)
    written = False
    try:
        if sources is not None and not target.exists():
            _make_wav(sources[row.id], target)
            written = True
        return Checked(row.id, written, *_read_pcm(target))
    except (OSError, ValueError, sf.LibsndfileError) as error:
        return Checked(row.id, written, error=str(error))


def _checked_rows(
    rows: list[Row], audio: Path, sources: dict[int, Path] | None, workers: int
) -> Iterator[Checked]:
    check = partial(_check_row, audio=audio, sources=sources)
    if workers == 1:
        yield from map(check, rows)
        return
    # Preserve manifest order and bound queued PCM buffers independently of corpus size.
    chunk = workers * 4
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for start in range(0, len(rows), chunk):
            yield from executor.map(check, rows[start : start + chunk])


def _process(
    rows: list[Row], audio: Path, sources: dict[int, Path] | None, workers: int
) -> dict[str, int | str | float | None]:
    digest = hashlib.sha256()
    written = invalid = 0
    min_rms = min_peak = float("inf")
    stream = _checked_rows(rows, audio, sources, workers)
    for row in tqdm(stream, total=len(rows), desc=rows[0].split, mininterval=10, disable=None):
        written += int(row.written)
        if row.error is not None:
            invalid += 1
            if invalid <= 5:
                LOG.error("ID %d failed: %s", row.id, row.error)
            continue
        digest.update(row.data)
        min_rms, min_peak = min(min_rms, row.rms), min(min_peak, row.peak)
    return {
        "expected": len(rows),
        "written": written,
        "valid": len(rows) - invalid,
        "invalid": invalid,
        "min_rms": min_rms if invalid < len(rows) else None,
        "min_peak": min_peak if invalid < len(rows) else None,
        "pcm_sha256": digest.hexdigest() if not invalid else None,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True, help="Processed WAV directory")
    parser.add_argument("--split", choices=["all", "train", "dev", "test"], default="all")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent file readers, 1–32")
    parser.add_argument("--asvspoof-la", type=Path, help="Extracted ASVspoof 2019 LA root")
    parser.add_argument("--codecfake", type=Path, help="Codecfake root containing label/ and audio")
    parser.add_argument(
        "--check", action="store_true", help="Read existing WAVs without raw data or writes"
    )
    parser.add_argument(
        "--verify-paper",
        action="store_true",
        help="Require the exact published manifest and author-side PCM fingerprints",
    )
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 32:
        parser.error("--workers must be between 1 and 32")
    if args.verify_paper and sha256(args.manifest) != PAPER_FILES["manifest.csv"]:
        raise ValueError("Manifest SHA-256 differs from the released paper manifest")
    rows = [r for r in read_rows(args.manifest) if args.split in ("all", r.split)]
    if not rows:
        raise ValueError(f"No manifest entries for {args.split}")
    groups: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        _subset(row)
        groups[row.split].append(row)
    sources = None if args.check else _sources(rows, args)
    root = args.audio.resolve()
    result = {key: _process(items, root, sources, args.workers) for key, items in groups.items()}
    if args.verify_paper:
        for split, report in result.items():
            report["matches_paper_pcm"] = report["pcm_sha256"] == PCM_SHA256[split]
    sys.stdout.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return int(
        any(item["invalid"] or not item.get("matches_paper_pcm", True) for item in result.values())
    )


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
