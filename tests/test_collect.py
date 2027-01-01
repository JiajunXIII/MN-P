"""The collector only reads synthetic CSV/JSON fixtures. It never constructs a model."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

from mnp.collect import main
from mnp.protocol import PAPER_FILES, RUNTIME_SHA256, SEEDS, SMALL_ROSTER_HASH, SPACES
from mnp.replay import TABLES, Table


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def _write(path: Path, obj: dict) -> Path:
    path.write_text(json.dumps(obj, allow_nan=False), encoding="utf8")
    return path


def _screen(directory: Path, indices: range) -> Path:
    directory.mkdir()
    config = {
        "smoke": False,
        "runtime": RUNTIME_SHA256,
        "mode": "fit",
        "config": {"seed": 3407, "batch_size": 4096},
        "test_rows": 190845,
        "cu_rows": 48603,
        "source_rows": 36486,
        "spaces": [SPACES[i][0] for i in indices],
    }
    _write(directory / "run.json", {"config": config})
    table = directory / "table1.csv"
    with table.open("w", encoding="utf8", newline="") as stream:
        rows = csv.writer(stream)
        rows.writerow(["candidate", "feature", "eer_percent", "cu_eer_percent", "source_f1"])
        for i in indices:
            code, matrix, _ = SPACES[i]
            # Empirical EER = half of a valid FNR with zero false positives.
            rows.writerow([code, matrix, f"{(12 - i) * 50 / 143523:.9f}", 50.0, 0.75295])
    return table


def _report(table: Table, systems: tuple[str, ...], seeds: tuple[int, ...]) -> dict:
    results = {}
    for name in systems:
        results[name] = {
            str(s): {
                "auc": 50.0,
                "eer": 50.0,
                "fake_miss": 100 * (s - 3400) / table.fake,
                "cu_eer": 50.0,
                "cu_fake_miss": 100 * (s - 3400) / table.cu_pairs,
            }
            for s in seeds
        }
    report = {
        "table": table.number,
        "unit": "percent",
        "smoke": False,
        "per_seed_percent": results,
        "three_seed_mean_percent": {"stale": {"cu_eer": 0}},
    }
    counts = {
        "rows": table.rows,
        "cu_rows": table.cu_pairs * 2,
        "fake_rows": table.fake,
        "cu_fake_rows": table.cu_pairs,
    }
    if table.number == 2:
        if any(name.startswith("mn-p-") for name in systems):
            report.update(b2_sha256=PAPER_FILES["b2.npy"], recomputed=False)
        return {**report, **counts, "manifest_sha256": PAPER_FILES["manifest.csv"]}
    report.update({k + "_per_seed": {str(s): v for s in seeds} for k, v in counts.items()})
    report["residual"] = "no-vocals" if "mn-s" in systems else "none"
    report["models"] = {
        str(s): {
            name: {
                "manifest": SMALL_ROSTER_HASH[s],
                "settings": {
                    "system": name,
                    "seed": s,
                    "smoke": False,
                    "residual": "no-vocals" if name == "mn-s" else "none",
                },
            }
            for name in systems
        }
        for s in seeds
    }
    return report


def test_full_tables_from_separate_batches(tmp_path: Path) -> None:
    path = tmp_path / "tables"
    t2, t3 = TABLES
    parts = [
        _screen(tmp_path / "screen-a", range(6)),
        _screen(tmp_path / "screen-b", range(11, 5, -1)),
        _write(tmp_path / "main.json", _report(t2, t2.systems[:4], SEEDS)),
        _write(tmp_path / "baseline.json", _report(t2, t2.systems[4:], SEEDS)),
        _write(tmp_path / "one.json", _report(t3, t3.systems, SEEDS[:1])),
        _write(tmp_path / "two.json", _report(t3, t3.systems, SEEDS[1:])),
    ]
    flags = [
        "--table1",
        *map(str, parts[:2]),
        "--table2",
        *map(str, parts[2:4]),
        "--table3",
        *map(str, parts[4:]),
        "--output",
        str(path),
    ]
    assert main(flags) == 0
    all_rows = _csv(path / "table1_all.csv")
    assert len(all_rows) == 12
    assert [r["candidate"] for r in _csv(path / "table1.csv")] == [
        c for c, _, _ in SPACES[::-1][:6]
    ]
    assert {r["candidate"]: r["feature"] for r in all_rows} == {c: n for c, n, _ in SPACES}
    for table in TABLES:
        rows = _csv(path / f"table{table.number}.csv")
        assert [r["system"] for r in rows] == list(table.systems)
        expected = 100 * (7 + 11 + 17) / (3 * table.cu_pairs)
        assert float(rows[0]["cu_fake_miss_percent"]) == pytest.approx(expected, abs=1e-8)
        assert len(_csv(path / f"table{table.number}_by_seed.csv")) == 3 * len(table.systems)
    text = (path / "tables.md").read_text(encoding="utf8")
    assert "B2-CB" in text and "B2-XV" in text and "50.000" in text
    sources = json.loads((path / "sources.json").read_text(encoding="utf8"))["inputs"]
    assert [item["table"] for item in sources] == [1, 1, 2, 2, 3, 3]
    for item, source in zip(sources, parts, strict=True):
        assert item["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
        if item["table"] == 1:
            config = source.with_name("run.json")
            assert item["run_sha256"] == hashlib.sha256(config.read_bytes()).hexdigest()
            assert item["mode"] == "fit"
    with pytest.raises(SystemExit):
        main(flags)


@pytest.mark.parametrize(
    "mode", ["missing", "swap", "smoke", "duplicate", "unit", "invalid", "roster"]
)
def test_bad_screening_input(tmp_path: Path, mode: str) -> None:
    path = _screen(tmp_path / "source", range(12 if mode != "missing" else 11))
    report = json.loads((path.parent / "run.json").read_text(encoding="utf8"))
    text = path.read_text(encoding="utf8")
    if mode == "swap":
        text = text.replace("b2_crossband", "b2_demucs_relation_fp_normal")
    elif mode == "smoke":
        report["config"]["smoke"] = True
    elif mode == "unit":
        text = text.replace("cu_eer_percent", "cu_eer")
    elif mode == "invalid":
        text = text.replace("0.75295", "1.01")
    elif mode == "roster":
        report["config"]["cu_rows"] = 8888
    elif mode == "duplicate":
        text += text.splitlines()[1] + "\n"
    path.write_text(text, encoding="utf8")
    _write(path.parent / "run.json", report)
    _reject(tmp_path, "--table1", path)


def _reject(tmp_path: Path, option: str, *paths: Path) -> None:
    output = tmp_path / "invalid"
    with pytest.raises(SystemExit):
        main([option, *map(str, paths), "--output", str(output)])
    assert not output.exists()


@pytest.mark.parametrize(
    "field,value",
    [
        ("smoke", True),
        ("smoke", 0),
        ("table", 3),
        ("unit", "fraction"),
        ("rows", 190845),
        ("manifest_sha256", "wrong"),
        ("cu_rows", 48603),
        ("cu_fake_rows", 222),
        ("fake_rows", 1111),
    ],
)
def test_wrong_experiment(tmp_path: Path, field: str, value: object) -> None:
    t = TABLES[0]
    data = _report(t, t.systems, SEEDS)
    data[field] = value
    _reject(tmp_path, "--table2", _write(tmp_path / "bad.json", data))


@pytest.mark.parametrize(
    "mode",
    [
        "duplicate",
        "duplicate_json",
        "missing_seed",
        "unknown",
        "smoke",
        "fraction",
        "wrong_ids",
        "bad_rate",
        "wrong_cu",
        "bad_model",
    ],
)
def test_invalid_ablation(tmp_path: Path, mode: str) -> None:
    table = TABLES[1]
    values = _report(table, table.systems, SEEDS)
    cases = values["per_seed_percent"]
    if mode == "missing_seed":
        cases["mn-p"].pop("3417")
    elif mode == "unknown":
        cases["m0-aasist"] = cases.pop("m0")
    elif mode == "smoke":
        values["models"]["3407"]["m0"]["settings"]["smoke"] = True
    elif mode == "fraction":
        cases["mn-s"]["3407"]["cu_fake_miss"] /= 100
    elif mode == "wrong_ids":
        values["models"]["3407"]["m0"]["manifest"] = SMALL_ROSTER_HASH[3411]
    elif mode == "bad_rate":
        cases["m0"]["3407"]["eer"] = 101
    elif mode == "wrong_cu":
        values["cu_fake_rows_per_seed"]["3417"] = 4444
    elif mode == "bad_model":
        values["models"]["3407"]["mn-p"]["settings"]["system"] = "mn-s"
    path = _write(tmp_path / "ablation.json", values)
    if mode == "duplicate_json":
        path.write_text('{"smoke":true,' + json.dumps(values)[1:], encoding="utf8")
    _reject(tmp_path, "--table3", *([path] * 2 if mode == "duplicate" else [path]))


def test_single_table_standalone(tmp_path: Path) -> None:
    t = TABLES[0]
    spec = _write(tmp_path / "run.json", _report(t, t.systems, SEEDS))
    target = tmp_path / "only"
    assert main(["--table2", str(spec), "--output", str(target)]) == 0
    assert {p.name for p in target.iterdir()} == {
        "table2.csv",
        "table2_by_seed.csv",
        "tables.md",
        "sources.json",
    }


def test_missing_system_is_not_a_main_table(tmp_path: Path) -> None:
    table = TABLES[0]
    path = _write(tmp_path / "only_main.json", _report(table, table.systems[:4], SEEDS))
    _reject(tmp_path, "--table2", path)


def test_valid_seed_subset_still_needs_all_seeds(tmp_path: Path) -> None:
    table = TABLES[1]
    path = _write(tmp_path / "subset.json", _report(table, table.systems, SEEDS[:2]))
    _reject(tmp_path, "--table3", path)


def test_explicit_unit_still_requires_attainable_error_rate(tmp_path: Path) -> None:
    table = TABLES[0]
    data = _report(table, table.systems, SEEDS)
    data["per_seed_percent"]["m0-aasist"]["3407"]["fake_miss"] /= 100
    _reject(tmp_path, "--table2", _write(tmp_path / "rescaled.json", data))


def test_repeated_option_is_not_silently_dropped(tmp_path: Path) -> None:
    table = TABLES[0]
    path = _write(tmp_path / "combined.json", _report(table, table.systems, SEEDS))
    with pytest.raises(SystemExit):
        main(["--table2", str(path), "--table2", str(path), "--output", str(tmp_path / "out")])


@pytest.mark.parametrize("issue", ["mode", "absent", "unknown", "config", "bundle"])
def test_no_mixed_screening_protocol(tmp_path: Path, issue: str) -> None:
    first = _screen(tmp_path / "first", range(6))
    second = _screen(tmp_path / "second", range(6, 12))
    for i, path in enumerate((first, second)):
        run = path.with_name("run.json")
        info = json.loads(run.read_bytes())
        cfg = info["config"]
        if issue == "bundle" or (issue == "mode" and i == 1):
            cfg.update(mode="fixed_heads", bundle_sha256=str(i) * 64)
        if issue == "absent":
            cfg.pop("mode")
        if issue == "unknown":
            cfg["mode"] = "smoke"
        if issue == "config" and i == 1:
            cfg["config"]["batch_size"] = 512
        _write(run, info)
    _reject(tmp_path, "--table1", first, second)


def test_fixed_heads_provenance_excludes_local_fields(tmp_path: Path) -> None:
    source = _screen(tmp_path / "sensitive-path", range(12))
    run = source.with_name("run.json")
    info = json.loads(run.read_bytes())
    info["config"].update(mode="fixed_heads", bundle_sha256="b" * 64)
    info["private"] = "local host"
    _write(run, info)
    target = tmp_path / "summary"
    assert main(["--table1", str(source), "--output", str(target)]) == 0
    body = (target / "sources.json").read_text(encoding="utf8")
    assert "local host" not in body and "sensitive-path" not in body
    item = json.loads(body)["inputs"][0]
    assert item["mode"] == "fixed_heads" and item["bundle_sha256"] == "b" * 64


@pytest.mark.parametrize("issue", ["different", "mode", "missing", "flag", "invalid", "old"])
def test_incompatible_mnp_cache(tmp_path: Path, issue: str) -> None:
    t = TABLES[0]
    a = _report(t, t.systems, SEEDS[:1])
    b = _report(t, t.systems, SEEDS[1:])
    if issue == "different":
        a.update(recomputed=True, b2_sha256="a" * 64)
        b.update(recomputed=True, b2_sha256="b" * 64)
    elif issue == "mode":
        a["recomputed"] = True
    elif issue == "missing":
        a.pop("b2_sha256")
    elif issue == "flag":
        a["recomputed"] = 0
    elif issue == "invalid":
        a.update(recomputed=True, b2_sha256="z" * 64)
    elif issue == "old":
        a.update(b2_sha256="a" * 64)
        b.update(b2_sha256="a" * 64)
    _reject(tmp_path, "--table2", _write(tmp_path / "a.json", a), _write(tmp_path / "b.json", b))


def test_mnp_recomputed_does_not_require_m0_b2(tmp_path: Path) -> None:
    t = TABLES[0]
    paths = []
    for name in t.systems:
        item = _report(t, (name,), SEEDS)
        if name.startswith("mn-p-"):
            item.update(b2_sha256="f" * 64, recomputed=True)
        item["local"] = "DO NOT RECORD"
        paths.append(str(_write(tmp_path / (name + ".json"), item)))
    output = tmp_path / "result"
    assert main(["--table2", *paths, "--output", str(output)]) == 0
    body = (output / "sources.json").read_text(encoding="utf8")
    assert "DO NOT RECORD" not in body
    sources = json.loads(body)["inputs"]
    assert [x.get("b2_sha256") for x in sources] == ["f" * 64] * 2 + [None] * 6
    assert [x["mode"] for x in sources] == ["recomputed"] * 2 + ["waveform_only"] * 6


@pytest.mark.parametrize("mismatch", ["within_seed", "across_seeds", "missing"])
def test_mn_s_source_must_be_consistent(tmp_path: Path, mismatch: str) -> None:
    t = TABLES[1]
    a = _report(t, t.systems, SEEDS[:1])
    b = _report(t, t.systems, SEEDS[1:])
    if mismatch == "missing":
        a.pop("residual")
    else:
        a["residual"] = "demucs"
    if mismatch == "across_seeds":
        a["models"]["3407"]["mn-s"]["settings"]["residual"] = "demucs"
    _reject(tmp_path, "--table3", _write(tmp_path / "a.json", a), _write(tmp_path / "b.json", b))
