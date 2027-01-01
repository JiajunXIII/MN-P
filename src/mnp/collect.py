"""Assemble new evaluation reports into the three MN-P tables without model execution."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .protocol import PAPER_FILES, RUNTIME_SHA256, SCREEN_COUNTS, SEEDS, SMALL_ROSTER_HASH, SPACES
from .replay import METRICS, TABLES, Table

LOG = logging.getLogger(__name__)
SCREEN_COLUMNS = ("candidate", "feature", "eer_percent", "cu_eer_percent", "source_f1")
SEED_KEYS = frozenset(map(str, SEEDS))
Run = tuple[str, str]
Scores = dict[Run, dict[str, float]]


@dataclass(frozen=True)
class Output:
    filename: str
    columns: tuple[str, ...]
    rows: list[tuple]
    title: str = ""
    sources: tuple[dict, ...] = ()


def _unique(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key}")
        result[key] = value
    return result


def _object(value: object, field: str) -> dict:
    if not isinstance(value, dict) or not value:
        raise ValueError(f"Missing or empty object {field}")
    return value


def _read(path: Path) -> tuple[dict, str]:
    data = path.read_bytes()
    raw = json.loads(data.decode("utf-8-sig"), object_pairs_hook=_unique)
    return _object(raw, path.name), hashlib.sha256(data).hexdigest()


def _digest(info: dict, field: str) -> str:
    value = info.get(field)
    if not isinstance(value, str) or not re.fullmatch("[a-f0-9]{64}", value):
        raise ValueError(f"Missing or invalid {field}")
    return value


def _expect(values: dict, required: dict) -> None:
    for field, expected in required.items():
        actual = values.get(field)
        if type(actual) is not type(expected) or actual != expected:
            raise ValueError(f"Expected {field}={expected!r}, received {actual!r}")


def _rate(value: object, metric: str, denominator: int) -> float:
    """Check units against the attainable rates on this particular empirical ROC."""
    if type(value) not in (int, float) or not 0 <= value <= 100:
        raise ValueError(f"Invalid percentage for {metric}")
    # Table 1 CSV rounds to nine decimals. Count ratios preserve at least this precision.
    nearest = round(value * denominator / 100) * 100 / denominator
    if abs(nearest - value) > 5.1e-10:
        raise ValueError(f"Inconsistent units, rounding or sample counts for {metric}")
    return float(value)


def _screen(path: Path) -> tuple[list[tuple], dict]:
    run, run_hash = _read(path.with_name("run.json"))
    cfg = _object(run.get("config"), "config")
    _expect(cfg, {"smoke": False, "runtime": RUNTIME_SHA256, **SCREEN_COUNTS})
    data = path.read_bytes()
    mode = cfg.get("mode")
    source = {
        "table": 1,
        "mode": mode,
        "sha256": hashlib.sha256(data).hexdigest(),
        "run_sha256": run_hash,
    }
    if mode == "fixed_heads":
        source["bundle_sha256"] = _digest(cfg, "bundle_sha256")
    elif mode == "fit":
        parameters = _object(cfg.get("config"), "readout settings")
        encoding = json.dumps(parameters, sort_keys=True, separators=(",", ":"), allow_nan=False)
        source["settings_sha256"] = hashlib.sha256(encoding.encode("utf8")).hexdigest()
    else:
        raise ValueError("Table 1 requires mode=fit or mode=fixed_heads")
    names = {code: name for code, name, _ in SPACES}
    values = []
    with io.StringIO(data.decode("utf-8-sig"), newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if tuple(next(reader, ())) != SCREEN_COLUMNS:
            raise ValueError(f"Expected Table 1 columns {SCREEN_COLUMNS}")
        for code, feature, eer, cu, f1 in reader:
            if names.get(code) != feature:
                raise ValueError(f"Candidate and feature ID disagree: {code}, {feature}")
            result = (
                code,
                feature,
                _rate(float(eer), "eer_percent", 2 * math.lcm(143523, 47322)),
                _rate(float(cu), "cu_eer_percent", 2 * math.lcm(44159, 4444)),
                float(f1),
            )
            if not 0 <= result[-1] <= 1:
                raise ValueError("Source F1 must be a fraction")
            values.append(result)
    if not values:
        raise ValueError("Empty screening CSV")
    source["candidates"] = sorted(r[0] for r in values)
    if not isinstance(cfg.get("spaces"), list) or sorted(cfg["spaces"]) != source["candidates"]:
        raise ValueError("Table 1 rows differ from run.json")
    return values, source


def screening(paths: Sequence[Path]) -> list[Output]:
    """Sort all twelve real feature IDs before selecting the lowest six EERs."""
    batches = [_screen(path) for path in paths]
    rows = [row for batch, _ in batches for row in batch]
    sources = tuple(src for _, src in batches)
    modes = {(s["mode"], s.get("bundle_sha256"), s.get("settings_sha256")) for s in sources}
    if len(modes) != 1:
        raise ValueError("Table 1 batches must share the mode and fixed bundle or fit settings")
    if sorted(row[0] for row in rows) != sorted(code for code, _, _ in SPACES):
        raise ValueError("Table 1 requires each of the 12 candidates exactly once")
    rows.sort(key=lambda r: (r[2], r[0]))
    return [
        Output("table1.csv", SCREEN_COLUMNS, rows[:6], "Table 1 · Six lowest pooled EERs", sources),
        Output("table1_all.csv", SCREEN_COLUMNS, rows),
    ]


def _check_roster(report: dict, table: Table, keys: set[Run]) -> None:
    counts = {
        "rows": table.rows,
        "fake_rows": table.fake,
        "cu_rows": 2 * table.cu_pairs,
        "cu_fake_rows": table.cu_pairs,
    }
    if table.number == 2:
        _expect(report, {**counts, "manifest_sha256": PAPER_FILES["manifest.csv"]})
        return
    seeds = {s for _, s in keys}
    for field, count in counts.items():
        obj = _object(report.get(field + "_per_seed"), field + "_per_seed")
        if set(obj) != seeds:
            raise ValueError(f"{field} seed mismatch")
        _expect(obj, dict.fromkeys(seeds, count))
    identities = _object(report.get("models"), "models")
    found = set()
    for seed, group in identities.items():
        for system, identity in _object(group, seed).items():
            if (system, seed) not in keys:
                raise ValueError(f"Unexpected Table 3 model {system}, seed {seed}")
            found.add((system, seed))
            _expect(_object(identity, "identity"), {"manifest": SMALL_ROSTER_HASH[int(seed)]})
            settings = _object(identity.get("settings"), "settings")
            _expect(settings, {"seed": int(seed), "system": system, "smoke": False})
            if system == "mn-s":
                if report.get("residual") not in ("demucs", "no-vocals"):
                    raise ValueError("Missing MN-S residual source")
                _expect(settings, {"residual": report["residual"]})
    if found != keys:
        raise ValueError("Missing Table 3 model metadata")


def _rates(values: dict, table: Table) -> dict[str, float]:
    if set(values) != set(METRICS):
        raise ValueError(f"Expected all five percentage metrics {METRICS}")
    real = table.rows - table.fake
    denoms = {
        "auc": 2 * real * table.fake,
        "eer": 2 * math.lcm(real, table.fake),
        "fake_miss": table.fake,
        "cu_eer": 2 * table.cu_pairs,
        "cu_fake_miss": table.cu_pairs,
    }
    return {m: _rate(values[m], m, denoms[m]) for m in METRICS}


def _load_report(path: Path, table: Table) -> tuple[Scores, dict]:
    raw, digest = _read(path)
    _expect(raw, {"smoke": False, "unit": "percent", "table": table.number})
    systems = _object(raw.get("per_seed_percent"), "per_seed_percent")
    entries = {}
    for name, runs in systems.items():
        if name not in table.systems:
            raise ValueError(f"Unexpected Table {table.number} system {name}")
        for seed, v in _object(runs, name).items():
            if seed not in SEED_KEYS:
                raise ValueError(f"Unknown seed {seed}")
            entries[name, seed] = _rates(_object(v, "metrics"), table)
    _check_roster(raw, table, set(entries))
    source = {
        "table": table.number,
        "sha256": digest,
        "runs": sorted(f"{name}-{seed}" for name, seed in entries),
    }
    if table.number == 3:
        source["mode"] = "small_split"
        if "mn-s" in systems:
            source["residual"] = raw["residual"]
    elif any(name.startswith("mn-p-") for name in systems):
        b2 = _digest(raw, "b2_sha256")
        recomputed = raw.get("recomputed")
        if type(recomputed) is not bool or (not recomputed and b2 != PAPER_FILES["b2.npy"]):
            raise ValueError("Expected explicit recomputed flag and matching MN-P B2 cache")
        source.update(
            mode="recomputed" if recomputed else "paper_cache",
            b2_sha256=b2,
            recomputed=recomputed,
        )
    else:
        source["mode"] = "waveform_only"
    return entries, source


def detectors(paths: Sequence[Path], table: Table) -> list[Output]:
    """Accept multiple batches but never combine duplicate model/seed pairs."""
    data: Scores = {}
    sources = []
    for path in paths:
        entries, source = _load_report(path, table)
        sources.append(source)
        duplicates = set(entries).intersection(data)
        if duplicates:
            raise ValueError(f"Repeated system/seed measurements {sorted(duplicates)}")
        data.update(entries)
    caches = {(s["b2_sha256"], s["recomputed"]) for s in sources if "b2_sha256" in s}
    if len(caches) > 1:
        raise ValueError("Table 2 MN-P batches used different B2 caches or recomputed flags")
    if len({s["residual"] for s in sources if "residual" in s}) > 1:
        raise ValueError("Table 3 MN-S batches used different residual sources")
    order = [(name, str(seed)) for name in table.systems for seed in SEEDS]
    missing = set(order) - data.keys()
    if missing:
        raise ValueError(f"Missing Table {table.number} system/seed pairs {sorted(missing)}")
    means = []
    for name in table.systems:
        values = [data[name, str(seed)] for seed in SEEDS]
        means.append((name, *(math.fsum(v[k] for v in values) / len(SEEDS) for k in table.metrics)))
    details = [(name, seed, *(data[name, seed][k] for k in METRICS)) for name, seed in order]
    stem = f"table{table.number}"
    return [
        Output(
            stem + ".csv",
            ("system", *(m + "_percent" for m in table.metrics)),
            means,
            f"Table {table.number} · Three-seed means",
            tuple(sources),
        ),
        Output(
            stem + "_by_seed.csv", ("system", "seed", *(m + "_percent" for m in METRICS)), details
        ),
    ]


def _format(row: tuple, digits: int) -> list[str]:
    return [v if isinstance(v, str) else f"{v:.{digits}f}" for v in row]


def _save(folder: Path, tables: list[Output]) -> None:
    folder.mkdir(parents=True, exist_ok=False)
    provenance = {"inputs": [src for table in tables for src in table.sources]}
    with (folder / "sources.json").open("x", encoding="utf8") as stream:
        json.dump(provenance, stream, indent=2, allow_nan=False)
        stream.write("\n")
    md = [
        "# MN-P evaluation results",
        "",
        "All rates are percentages. Source F1 is a fraction.",
        "Detector means use seeds 3407, 3411 and 3417.",
        "See [input modes and SHA-256 values](sources.json).",
        "",
    ]
    for table in tables:
        with (folder / table.filename).open("x", encoding="utf8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(table.columns)
            writer.writerows(_format(row, 9) for row in table.rows)
        if table.title:
            md.extend(
                [
                    "## " + table.title,
                    "",
                    "| " + " | ".join(table.columns) + " |",
                    "| " + " | ".join(["---"] * len(table.columns)) + " |",
                ]
            )
            md.extend("| " + " | ".join(_format(row, 3)) + " |" for row in table.rows)
            md.append("")
        if table.filename == "table1.csv":
            md.extend(
                [
                    (
                        "B2-CB is the original-waveform representation. B2-XV is the cross-view "
                        "relation. The original paper labels its second row B2-XV, but its values "
                        "belong to B2-CB. See [all 12 candidates](table1_all.csv)."
                    ),
                    "",
                ]
            )
    (folder / "tables.md").write_text("\n".join(md), encoding="utf8")


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table1", action="extend", nargs="+", type=Path, metavar="CSV")
    parser.add_argument("--table2", action="extend", nargs="+", type=Path, metavar="JSON")
    parser.add_argument("--table3", action="extend", nargs="+", type=Path, metavar="JSON")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = make_parser()
    args = parser.parse_args(argv)
    if not (args.table1 or args.table2 or args.table3):
        parser.error("Select at least one table")
    try:
        tables = screening(args.table1) if args.table1 else []
        for table, inputs in zip(TABLES, (args.table2, args.table3), strict=True):
            if inputs:
                tables.extend(detectors(inputs, table))
        _save(args.output, tables)
    except (OSError, ValueError, TypeError, csv.Error, OverflowError) as exc:
        parser.error(str(exc))
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    LOG.info("Wrote %s", args.output / "tables.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
