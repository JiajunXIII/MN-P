"""Build a path-independent runtime.csv from the authors' original audit and split files."""

from __future__ import annotations

import argparse
import csv
import logging
from collections.abc import Iterator
from pathlib import Path

from mnp.data import sha256
from mnp.roster import NORMAL_COUNT, RUNTIME_SHA256, SOURCE_COUNT, Record, write_runtime

SPLIT = "4893aaca22006e8c75c3340eee884fc03913998c7c600f0e736fbd951a640d42"
ENERGY = "cedf8aff1ee316d0fbf1e1ebb2d7472a196f68290c61093e5319f05319fe0bcd"
NORMAL = "590755af3f4b94e558fdd175457da5444817c5f7274272c68826e0cef09734b6"
LOG = logging.getLogger(__name__)


def from_archives(split: Path, energy: Path, normal: Path) -> Iterator[Record]:
    """Recover both orders and verify every selected ID against the saved runtime."""
    for path, expected in ((split, SPLIT), (energy, ENERGY), (normal, NORMAL)):
        if sha256(path) != expected:
            raise ValueError(f"Wrong version of {path.name}")
    with (
        split.open(encoding="utf-8-sig", newline="") as src,
        energy.open(encoding="utf-8-sig", newline="") as log,
        normal.open(encoding="utf-8-sig", newline="") as filtered,
    ):
        valid = (
            r
            for r in csv.DictReader(src)
            if r["sample_id"] != "asvspoof2019_la::train::LA_T_8509212"
        )
        retained = csv.DictReader(filtered)
        count = total = 0
        for i, (r, audit) in enumerate(zip(valid, csv.DictReader(log), strict=True)):
            if i != int(audit["runtime_row_idx"]) or r["sample_id"] != audit["sample_id"]:
                raise ValueError(f"Misaligned energy audit at row {i}")
            ok = float(audit["rms_x"]) >= 0.01 and float(audit["max_abs_x"]) >= 0.03
            if ok != (audit["energy_tier"] == "normal"):
                raise ValueError(f"Incorrect energy status at row {i}")
            record = Record(
                count if ok else -1,
                r["relative_path"].replace("\\", "/"),
                r["split_phase2"],
                int(r["real_fake"] == "fake"),
                r["phase2_bucket"],
                r["dataset"],
                r["domain"],
                r["source_label"],
                i,
                r["speaker"],
            )
            if ok:
                saved = next(retained, None)
                if saved is None:
                    raise ValueError(f"Normal split ended early at source row {i}")
                expected = (
                    i,
                    count,
                    r["sample_id"],
                    record.split,
                    record.label,
                    record.bucket,
                    record.source,
                    record.speaker,
                )
                actual = (
                    int(saved["source_runtime_row_idx"]),
                    int(saved["runtime_row_idx"]),
                    saved["sample_id"],
                    saved["split"],
                    int(saved["label_binary"]),
                    saved["bucket"],
                    saved["source_label"],
                    saved["speaker"],
                )
                if expected != actual:
                    raise ValueError(f"Normal split drift at {i}")
                count += 1
            total += 1
            yield record
        if next(retained, None) is not None or (total, count) != (SOURCE_COUNT, NORMAL_COUNT):
            raise ValueError("Unexpected source or normal row count")


def write_exclusions(runtime: Path, target: Path) -> None:
    """Export only the excluded pre-filter positions from a verified roster."""
    if sha256(runtime) != RUNTIME_SHA256:
        raise ValueError("Unexpected runtime SHA-256")
    with runtime.open("r", encoding="utf-8", newline="") as stream:
        ids = [r["source_row"] for r in csv.DictReader(stream) if r["id"] == "-1"]
    if len(ids) != SOURCE_COUNT - NORMAL_COUNT:
        raise ValueError("Unexpected energy exclusion count")
    target.parent.mkdir(exist_ok=True, parents=True)
    with target.open("x", encoding="ascii", newline="\n") as handle:
        handle.write("\n".join(ids) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("split", "energy", "normal", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--exclusions-output", type=Path, help="Optional new exclusions.txt")
    args = parser.parse_args()
    extra = args.exclusions_output
    if extra and (extra.exists() or extra.is_symlink() or extra.resolve() == args.output.resolve()):
        parser.error("--exclusions-output must point to a separate new file")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    digest = write_runtime(args.output, from_archives(args.split, args.energy, args.normal))
    LOG.info("runtime.csv  %s", digest)
    if extra:
        write_exclusions(args.output, extra)
        LOG.info("exclusions.txt  %s", sha256(extra))


if __name__ == "__main__":
    main()
