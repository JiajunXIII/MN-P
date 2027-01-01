"""Check Table 3 manifests, selected B2 inputs and optional waveform headers."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import soundfile as sf

from ..data import CU, SEEDS
from .splits import ROSTER_HASH, SmallInputs


def header_summary(root: Path, relative_paths: list[str]) -> dict[str, int]:
    """Verify recorded header attributes only. Never decode or transform audio."""
    base = root.resolve()
    invalid = 0
    example = ""
    for name in relative_paths:
        path = (base / name).resolve()
        if not path.is_relative_to(base):
            raise ValueError("Audio path outside the selected directory")
        try:
            info = sf.info(str(path))
            actual = (info.format, info.subtype, info.samplerate, info.channels, info.frames)
            if actual == ("WAV", "PCM_16", 16000, 1, 64000):
                continue
        except (OSError, sf.LibsndfileError):
            pass
        invalid += 1
        example = example or name
    if invalid:
        raise ValueError(f"{invalid} invalid or missing WAV headers, first file {example}")
    return {"valid": len(relative_paths), "invalid": invalid}


def verify(args: argparse.Namespace) -> None:
    if args.no_vocals and args.system in ("m0", "mn-p"):
        raise ValueError("Only MN-S requires residual audio")
    if args.no_vocals and args.audio and args.no_vocals.resolve() == args.audio.resolve():
        raise ValueError("Original and no-vocals audio need different directories")
    seen = {}
    details = {}
    for seed in SEEDS:
        inputs = SmallInputs.load(args.inputs, seed, args.system in (None, "mn-p"))
        splits = Counter(row.split for row in inputs.rows)
        cu = [row.label for row in inputs.rows if row.bucket == CU]
        details[seed] = {
            "manifest_sha256": ROSTER_HASH[seed],
            "b2_sha256": inputs.feature_hash or None,
            "counts": splits,
            "cu_real": cu.count(0),
            "cu_fake": cu.count(1),
        }
        for row in inputs.rows:
            if seen.setdefault(row.id, row.path) != row.path:
                raise ValueError("A runtime row maps to multiple recording paths")
    paths = list(seen.values())
    if len(paths) != 14434 or len(set(paths)) != len(paths):
        raise ValueError("Unexpected number of distinct Table 3 recordings")
    report = {
        "table": 3,
        "system": args.system or "all",
        "seeds": details,
        "unique_recordings": len(paths),
        "original_headers": header_summary(args.audio, paths) if args.audio else None,
        "residual_headers": header_summary(args.no_vocals, paths) if args.no_vocals else None,
    }
    json.dump(report, sys.stdout, indent=2, allow_nan=False)
    sys.stdout.write("\n")
