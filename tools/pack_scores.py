"""Build a de-identified score archive from the original experiment folders.

Run after installing the package. Both input roots are dataset directories
containing experiments/stage5_version_b_sequence_moef. Neither is modified.
The output contains only labels, CU flags, spoof scores and dev thresholds.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import secrets
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mnp.replay import SEEDS, TABLES, compare, replay

LOGGER = logging.getLogger(__name__)
EXPERIMENTS = Path("experiments") / "stage5_version_b_sequence_moef"
FINAL = "version_b_full_final_label_matched_50758_no_csam_weighted_optimized_v2"
BASELINES = "baseline_comparison_full_final_3seed_50758"
BOUNDED = "stage_b_main_bounded_2000_balanced_multiepoch_no_csam"
SEQUENCE = "admission_b2_no_vocals_sequence_bounded_2000_balanced_multiepoch_no_csam"
AASIST = {
    "m0": "xlsr_sequence_moef_mixed_binary_aasist",
    "mn-p": "xlsr_sequence_moef_b2_crossview_gate_aasist",
    "mn-s": "xlsr_sequence_moef_b2_no_vocals_sequence_crossview_gate_aasist",
}
COMPARISONS = {
    "m0-nes2net": ("ablation_v1", "m0_10_nes2net"),
    "mn-p-nes2net": ("ablation_v1", "mn_p_10_nes2net"),
    "fad": ("", "fad_24"),
    "w2v2-aasist-csam": ("", "w2v2_aasist_csam"),
    "xls-r-sls": ("supplemental_v1", "xlsr_sls_24"),
    "w2v2-nes2net": ("supplemental_v1", "w2v2_nes2net"),
}
BUCKETS = ("vocoder_eval", "codec_seen_eval", "codec_unseen_eval", "codec_alm_eval")


def _absolute(path: Path) -> Path:
    """Support legacy Windows run names beyond the standard MAX_PATH limit."""
    value = os.path.abspath(path)
    if os.name != "nt" or value.startswith("\\\\?\\"):
        return Path(value)
    if value.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + value[2:])
    return Path("\\\\?\\" + value)


@dataclass(frozen=True)
class Sources:
    archive: Path
    runs: Path

    def predictions(self, table: int, system: str, seed: int) -> Path:
        """Resolve the original primary predictions, never the full pool."""
        if table == 3:
            experiment = Path(SEQUENCE) / "formal" if system == "mn-s" else Path(BOUNDED)
            run = self.archive / experiment / f"b_main_mixed_train_seed{seed}_no_csam"
            return run / AASIST[system] / "test_predictions.csv"
        if system in COMPARISONS:
            folder, arm = COMPARISONS[system]
            run = self.runs / BASELINES / folder / "formal" / f"seed{seed}" / arm
        else:
            parent = self.archive if seed == 3407 else self.runs
            role = "pilot" if seed == 3407 else "full"
            arm = AASIST[system.removesuffix("-aasist")]
            run = parent / FINAL / f"{role}_seed{seed}" / arm
        return run / "primary_test_predictions.csv"


@dataclass(frozen=True)
class Run:
    ids: np.ndarray
    labels: np.ndarray
    buckets: np.ndarray
    scores: np.ndarray
    threshold: float

    @property
    def cu(self) -> np.ndarray:
        return self.buckets == "codec_unseen_eval"

    def check_alignment(self, other: Run, key: str) -> None:
        for field in ("ids", "labels", "buckets"):
            if not np.array_equal(getattr(self, field), getattr(other, field)):
                raise ValueError(f"{key} has inconsistent {field} across paired runs")


def read_run(path: Path) -> Run:
    """Validate and sort a run by temporary private row identifiers."""
    audit = json.loads(path.with_name("dev_metrics.json").read_text(encoding="utf-8-sig"))
    threshold = float(audit["dev_eer_threshold"])
    rows: list[tuple[int, int, str, float]] = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            index = int(row["runtime_row_idx"])
            label = int(row["label_binary"])
            score = float(row["spoof_score"])
            bucket = row["bucket"]
            if index < 0 or label not in (0, 1) or bucket not in BUCKETS:
                raise ValueError(f"Invalid metadata in {path}")
            if not 0 <= score <= 1 or not 0 <= threshold <= 1.000001:
                raise ValueError(f"Invalid score or threshold in {path}")
            if int(row["pred_label"]) != int(score >= threshold):
                raise ValueError(f"Saved pred_label disagrees with the dev threshold in {path}")
            rows.append((index, label, bucket, score))
    if not rows:
        raise ValueError(f"No scores in {path}")
    rows.sort()
    ids, labels, buckets, scores = zip(*rows, strict=True)
    if len(set(ids)) != len(ids):
        raise ValueError(f"Found duplicate runtime_row_idx in {path}")
    return Run(
        np.asarray(ids, dtype=np.int64),
        np.asarray(labels, dtype=np.uint8),
        np.asarray(buckets),
        np.asarray(scores, dtype=np.float64),
        threshold,
    )


def pack(sources: Sources, shuffle_seed: int) -> dict[str, np.ndarray]:
    """Keep all paired runs in each group aligned under a private permutation."""
    rng = np.random.default_rng(shuffle_seed)
    arrays: dict[str, np.ndarray] = {}
    rosters: dict[str, tuple[Run, np.ndarray]] = {}
    for table in TABLES:
        for seed in SEEDS:
            group = table.group(seed)
            for system in table.systems:
                key = table.key(system, seed)
                run = read_run(sources.predictions(table.number, system, seed))
                if group not in rosters:
                    order = rng.permutation(len(run.ids))
                    rosters[group] = (run, order)
                    arrays[f"{group}_labels"] = run.labels[order]
                    arrays[f"{group}_cu"] = run.cu[order]
                reference, order = rosters[group]
                reference.check_alignment(run, key)
                arrays[f"{key}_scores"] = run.scores[order]
                arrays[f"{key}_threshold"] = np.array(run.threshold)
    return arrays


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", required=True, type=Path)
    parser.add_argument("--runs-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--shuffle-seed",
        type=int,
        help="Private export seed. By default draw a fresh one and discard it.",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    output = _absolute(args.output)
    if output.suffix != ".npz" or output.exists():
        parser.error("Choose a new .npz file. Existing files will not be overwritten.")
    sources = Sources(
        _absolute(args.archive_root) / EXPERIMENTS,
        _absolute(args.runs_root) / EXPERIMENTS,
    )
    seed = args.shuffle_seed if args.shuffle_seed is not None else secrets.randbits(128)
    reference = Path(__file__).resolve().parents[1] / "protocol" / "reference.csv"
    try:
        arrays = pack(sources, seed)
        _, means = replay(arrays)
        if not compare(means, reference):
            parser.error("The inputs do not reproduce the archived results")
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as handle:
            np.savez_compressed(handle, **arrays)
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    LOGGER.info("Saved %s (%d bytes) SHA-256 %s", args.output, output.stat().st_size, digest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
