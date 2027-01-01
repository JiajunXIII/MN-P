"""Replay Tables 2 and 3 from de-identified prediction arrays using NumPy."""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from mnp.metrics import evaluate
from mnp.protocol import SEEDS

LOGGER = logging.getLogger(__name__)
METRICS = ("auc", "eer", "fake_miss", "cu_eer", "cu_fake_miss")
Metrics = dict[str, float]
Runs = dict[tuple[int, str, int], Metrics]
Means = dict[tuple[int, str], Metrics]


@dataclass(frozen=True)
class Table:
    """Each main run shares one test set. The ablation resamples per seed."""

    number: int
    systems: tuple[str, ...]
    rows: int
    fake: int
    cu_pairs: int

    @property
    def metrics(self) -> tuple[str, ...]:
        return METRICS if self.number == 2 else METRICS[-2:]

    def group(self, seed: int) -> str:
        return "t2" if self.number == 2 else f"t3_{seed}"

    def key(self, system: str, seed: int) -> str:
        return f"t{self.number}_{system}_{seed}"

    def fields(self) -> set[str]:
        names: set[str] = set()
        for seed in SEEDS:
            names.update(f"{self.group(seed)}_{suffix}" for suffix in ("labels", "cu"))
            for system in self.systems:
                key = self.key(system, seed)
                names.update((f"{key}_scores", f"{key}_threshold"))
        return names


TABLES = (
    Table(
        2,
        (
            "mn-p-aasist",
            "mn-p-nes2net",
            "m0-aasist",
            "m0-nes2net",
            "fad",
            "w2v2-aasist-csam",
            "xls-r-sls",
            "w2v2-nes2net",
        ),
        rows=39_996,
        fake=22_220,
        cu_pairs=4_444,
    ),
    Table(3, ("m0", "mn-s", "mn-p"), rows=2_000, fake=1_111, cu_pairs=222),
)


def _validate_roster(table: Table, labels: np.ndarray, cu: np.ndarray) -> None:
    for vector in (labels, cu):
        if vector.shape != (table.rows,) or vector.dtype.kind not in "biu":
            raise ValueError(f"Table {table.number} expects {table.rows} binary entries")
        if not np.all((vector == 0) | (vector == 1)):
            raise ValueError("Labels and CU masks must be binary")
    in_cu = cu.astype(bool)
    if labels.sum() != table.fake or in_cu.sum() != 2 * table.cu_pairs:
        raise ValueError(f"Table {table.number} label or CU counts differ from the protocol")
    if labels[in_cu].sum() != table.cu_pairs:
        raise ValueError("CU must have an equal number of real and fake samples")


def _score_run(
    arrays: Mapping[str, np.ndarray],
    key: str,
    labels: np.ndarray,
    cu: np.ndarray,
) -> Metrics:
    scores = arrays[f"{key}_scores"]
    threshold = arrays[f"{key}_threshold"]
    if scores.dtype.kind != "f" or not np.all((scores >= 0) & (scores <= 1)):
        raise ValueError(f"{key} needs fake probabilities in [0, 1]")
    if threshold.shape or threshold.dtype.kind != "f" or not 0 <= float(threshold) <= 1.000001:
        raise ValueError(f"{key} has an invalid development threshold")
    return evaluate(labels, scores, cu, float(threshold))


def replay(arrays: Mapping[str, np.ndarray]) -> tuple[Runs, Means]:
    """Return per-run and three-seed metrics, in fractions, for both tables."""
    expected = set.union(*(table.fields() for table in TABLES))
    actual = set(arrays)
    if expected != actual or len(arrays) != len(expected):
        raise ValueError(
            "Expected exactly one array for each score field. "
            f"Missing {sorted(expected - actual)}, unexpected {sorted(actual - expected)}"
        )
    runs: Runs = {}
    means: Means = {}
    for table in TABLES:
        for seed in SEEDS:
            group = table.group(seed)
            labels, cu = arrays[f"{group}_labels"], arrays[f"{group}_cu"]
            _validate_roster(table, labels, cu)
            for system in table.systems:
                key = table.key(system, seed)
                runs[table.number, system, seed] = _score_run(arrays, key, labels, cu)
        for system in table.systems:
            per_seed = [runs[table.number, system, seed] for seed in SEEDS]
            means[table.number, system] = {
                name: float(np.mean([run[name] for run in per_seed])) for name in table.metrics
            }
    return runs, means


def _default_reference() -> Path:
    relative = Path("protocol") / "reference.csv"
    candidates = (
        Path(__file__).resolve().parents[2] / relative,
        Path(sys.prefix) / "share" / "mnp" / "reference.csv",
        Path.cwd() / relative,
    )
    return next((path for path in candidates if path.is_file()), candidates[0])


def compare(means: Means, path: Path) -> bool:
    """Show printed differences and check all recomputed values at paper precision."""
    expected = {
        (table.number, system, metric)
        for table in TABLES
        for system in table.systems
        for metric in table.metrics
    }
    matched = True
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = int(row["table"]), row["system"], row["metric"]
            if key not in expected:
                raise ValueError(f"Duplicate or unknown reference cell {key}")
            expected.remove(key)
            table, system, metric = key
            actual = f"{100 * means[table, system][metric]:.3f}"
            if actual != row["paper_percent"]:
                LOGGER.info(
                    "Table %d %s %s | paper %s%% | replay %s%%",
                    table,
                    system,
                    metric,
                    row["paper_percent"],
                    actual,
                )
            if actual != row["archive_percent"]:
                matched = False
                LOGGER.error(
                    "Archive mismatch for %s | expected %s%% | replay %s%%",
                    key,
                    row["archive_percent"],
                    actual,
                )
    if expected:
        raise ValueError(f"Reference is missing cells {sorted(expected)}")
    return matched


def _report(runs: Runs, means: Means, by_seed: bool) -> None:
    for table in TABLES:
        LOGGER.info("Table %d (%%) | system | %s", table.number, " | ".join(table.metrics))
        for system in table.systems:
            if by_seed:
                for seed in SEEDS:
                    row = runs[table.number, system, seed]
                    values = " | ".join(f"{100 * row[name]:.3f}" for name in table.metrics)
                    LOGGER.info("  %s %d | %s", system, seed, values)
            row = means[table.number, system]
            values = " | ".join(f"{100 * row[name]:.3f}" for name in table.metrics)
            LOGGER.info("%s mean | %s", system, values)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Path to scores.npz")
    parser.add_argument("--reference", type=Path, default=_default_reference())
    parser.add_argument("--by-seed", action="store_true", help="Also print the 33 individual runs")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    try:
        arrays = np.load(args.archive, allow_pickle=False)
        if not isinstance(arrays, np.lib.npyio.NpzFile):
            parser.error("Expected a compressed NPZ score archive")
        with arrays:
            runs, means = replay(arrays)
        _report(runs, means, args.by_seed)
        if not compare(means, args.reference):
            return 1
    except (OSError, ValueError, KeyError, BadZipFile, EOFError) as exc:
        parser.error(str(exc))
    LOGGER.info("All 46 cells match the archived score replay at three decimal places.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
