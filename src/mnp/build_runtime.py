"""Rebuild the ordered English-only corpus from official label files and local recordings."""

from __future__ import annotations

import argparse
import logging
import re
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from itertools import islice
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from tqdm import tqdm

from .prepare import ASV_PROTOCOLS, CODEC_TEST, _inside
from .roster import NORMAL_COUNT, SOURCE_COUNT, Record, write_runtime

LOG = logging.getLogger(__name__)
ASV = "asvspoof2019_la"
CODEC = "codecfake"
EMPTY_TRAIN_ID = "LA_T_8509212"


@dataclass(frozen=True)
class Entry:
    row: Record
    original: str


def parse_entry(dataset: str, subset: str, line: str) -> Entry | None:
    """Apply the same language, subset and label rules as the paper manifest."""
    if dataset == ASV:
        speaker, stem, _, attack, kind = line.split()
        if subset not in ASV_PROTOCOLS or kind not in {"bonafide", "spoof"}:
            raise ValueError("Invalid ASVspoof LA protocol")
        if subset == "train" and stem == EMPTY_TRAIN_ID:
            return None
        label = int(kind == "spoof")
        source = attack if label else "bonafide"
        relative = f"{dataset}/{subset}/{stem}.wav"
        original = f"ASVspoof2019_LA_{subset}/flac/{stem}.flac"
        bucket = "vocoder_eval" if subset == "eval" else "train_dev"
        domain = "vocoder"
    elif dataset == CODEC:
        name, kind, attack = line.split()
        if not Path(name).suffix or any(s in name for s in ("/", "\\", ":")):
            raise ValueError("Unsafe Codecfake filename")
        if kind not in {"fake", "real"}:
            raise ValueError("Invalid Codecfake label")
        if subset not in ("train", "dev", *CODEC_TEST):
            return None
        stem = Path(name).stem
        speaker = re.sub(r"^(F\d{2}|L\d)_", "", stem).split("_")[0]
        source = attack
        if attack.isdigit():
            source = "real" if int(attack) == 0 else f"F{int(attack):02d}"
        if not re.fullmatch(r"p\d+", speaker) or source == "L3":
            return None
        label = int(kind == "fake")
        directory = f"test/{subset}" if subset in CODEC_TEST else subset
        relative = f"{dataset}/{directory}/{stem}.wav"
        original = f"{directory}/{name}"
        bucket = CODEC_TEST.get(subset, "train_dev")
        domain = "codec"
    else:
        raise ValueError("Unknown corpus")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", stem):
        raise ValueError("Unsafe recording stem")
    split = subset if subset in ("train", "dev") else "test"
    return Entry(
        Record(-1, relative, split, label, bucket, dataset, domain, source, -1, speaker), original
    )


def entries(root: Path, dataset: str, subset: str) -> Iterator[Entry]:
    name = (
        f"ASVspoof2019_LA_cm_protocols/{ASV_PROTOCOLS[subset]}"
        if dataset == ASV
        else f"label/{subset}.txt"
    )
    with _inside(root.resolve(), name).open(encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            item = parse_entry(dataset, subset, line)
            if item is not None:
                yield item


def from_official(asv: Path, codec: Path) -> Iterator[Entry]:
    """Never sort published protocols by filename. Their input order defines the row IDs."""
    for subset in ("train", "dev", "eval"):
        yield from entries(asv, ASV, subset)
    for subset in ("train", "dev", *CODEC_TEST):
        yield from entries(codec, CODEC, subset)


def keep_clip(samples: np.ndarray) -> bool:
    """Apply energy filtering after the original four-second PCM16 round trip."""
    if not samples.size or not np.isfinite(samples).all():
        raise ValueError("Invalid waveform")
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    return rms >= 0.01 and float(np.abs(samples).max()) >= 0.03


def check_fixed(target: Path) -> bool:
    """Read an existing PCM16 clip without changing it, including weak and quiet clips."""
    if not target.is_file():
        raise FileNotFoundError(f"Missing fixed WAV: {target}")
    with sf.SoundFile(str(target), mode="r") as f:
        if (f.format, f.subtype, f.samplerate, f.channels, len(f)) != (
            "WAV",
            "PCM_16",
            16000,
            1,
            64000,
        ):
            raise ValueError(f"Existing file is not fixed PCM16: {target}")
        samples = f.read(dtype="float32")
    if samples.shape != (64000,):
        raise ValueError(f"Truncated fixed WAV: {target}")
    return keep_clip(samples)


def prepare_clip(item: Entry, asv: Path, codec: Path, audio: Path) -> bool:
    """Prepare missing files from raw recordings, preserving the full pre-filter cohort."""
    from .separation import prepare_audio

    target = _inside(audio.resolve(), item.row.path)
    if target.exists():
        return check_fixed(target)
    corpus = asv if item.row.dataset == ASV else codec
    source = _inside(corpus.resolve(), item.original)
    samples = prepare_audio(source)[0].numpy()
    target.parent.mkdir(exist_ok=True, parents=True)
    with target.open("xb") as stream:
        sf.write(stream, samples, 16000, format="WAV", subtype="PCM_16")
    return keep_clip(samples)


def assign_ids(decisions: Iterable[tuple[Entry, bool]]) -> Iterator[Record]:
    index = 0
    for original, (item, keep) in enumerate(decisions):
        yield replace(item.row, id=index if keep else -1, source_row=original)
        index += int(keep)


def read_exclusions(path: Path) -> set[int]:
    ids = [int(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]
    if (
        len(ids) != SOURCE_COUNT - NORMAL_COUNT
        or ids != sorted(set(ids))
        or ids[0] < 0
        or ids[-1] >= SOURCE_COUNT
    ):
        raise ValueError("Expected the sorted 735 pre-filter row positions")
    return set(ids)


def prepare_all(args: argparse.Namespace) -> Iterator[tuple[Entry, bool]]:
    source = from_official(args.asvspoof_la, args.codecfake)
    if args.exclusions:
        excluded = read_exclusions(args.exclusions)
        for i, item in enumerate(source):
            yield item, i not in excluded
        return

    audio = args.audio.resolve()

    def process(item: Entry) -> bool:
        if args.fixed_only:
            return check_fixed(_inside(audio, item.row.path))
        return prepare_clip(item, args.asvspoof_la, args.codecfake, audio)

    if not args.fixed_only:
        torch.set_num_threads(1)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        while group := list(islice(source, 8 * args.workers)):
            yield from zip(group, pool.map(process, group), strict=True)


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asvspoof-la", required=True, type=Path)
    parser.add_argument("--codecfake", required=True, type=Path)
    parser.add_argument("--output", type=Path, required=True, help="New runtime.csv")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--audio",
        type=Path,
        help="Fixed WAV root. Without --fixed-only, create missing clips from raw recordings.",
    )
    group.add_argument(
        "--exclusions", type=Path, help="Only rebuild metadata using audited energy exclusions"
    )
    parser.add_argument(
        "--fixed-only",
        action="store_true",
        help="Read existing fixed WAVs only. Never prepare missing recordings.",
    )
    parser.add_argument("--workers", type=int, default=4)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = make_parser()
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 32:
        parser.error("--workers must be in 1..32")
    if args.fixed_only:
        if args.audio is None or not args.audio.is_dir():
            parser.error("--fixed-only requires --audio pointing to an existing WAV root")
        if args.output.resolve().is_relative_to(args.audio.resolve()):
            parser.error("Place the output CSV outside the read-only WAV root")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    stream = tqdm(prepare_all(args), total=SOURCE_COUNT, desc="English corpus", mininterval=5)
    LOG.info("Verified corpus SHA-256 %s", write_runtime(args.output, assign_ids(stream)))


if __name__ == "__main__":
    main()
