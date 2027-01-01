"""Parse every generated command, without invoking any workflow or model."""

import argparse
import importlib
import shlex
from collections import Counter
from pathlib import Path

import pytest

from mnp import recipe
from mnp.protocol import BASELINE_SYSTEMS, MAIN_SYSTEMS, SEEDS, SMALL_SYSTEMS
from mnp.small.__main__ import parse_args as small_args


def _parse(step: recipe.Step) -> argparse.Namespace:
    name = step.args[2]
    if name == "mnp.small":
        return small_args(step.args[3:])
    module = name + ".__main__" if name in ("mnp.features", "mnp.baselines") else name
    return importlib.import_module(module).make_parser().parse_args(step.args[3:])


@pytest.mark.parametrize("start", ["raw", "fixed", "matrices"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_planned_runs(start: str, device: str) -> None:
    args = recipe.parse_args(["--start", start, "--device", device])
    commands = list(recipe.steps(args))
    jobs = [(item.args[2], _parse(item)) for item in commands]
    assert jobs[-1][0] == "mnp.collect"
    assert all(not getattr(cfg, "smoke", False) for _, cfg in jobs)
    assert all(not getattr(cfg, "resume", False) for _, cfg in jobs)
    counts = Counter(name for name, cfg in jobs)
    assert counts["mnp.features"] == (0 if start == "matrices" else 2)
    if start != "matrices":
        assert jobs[0][1].fixed_only is (start == "fixed")
        assert jobs[1][1].check_only and not jobs[2][1].check_only
        assert jobs[2][1].small_stems_only
        assert jobs[2][1].save_no_vocals == args.stems
    assert counts["mnp.fit_screening"] == 1
    fits = [cfg for _, cfg in jobs if hasattr(cfg, "seed")]
    assert len(fits) == 33
    systems = MAIN_SYSTEMS + BASELINE_SYSTEMS + SMALL_SYSTEMS
    assert {(job.system, job.seed) for job in fits} == {(s, n) for s in systems for n in SEEDS}
    heads = [p for _, c in jobs for p in getattr(c, "weights", ())]
    assert len(heads) == 33 and set(heads) == {cfg.output / "best.safetensors" for cfg in fits}
    for cfg in fits:
        assert cfg.device == device
        if cfg.system.startswith("m0-") or cfg.system in BASELINE_SYSTEMS:
            assert cfg.manifest == args.manifest
        if cfg.system.startswith("mn-p-"):
            assert cfg.recomputed == (start != "matrices")
        if cfg.system in SMALL_SYSTEMS:
            assert bool(cfg.no_vocals) == (cfg.system == "mn-s")
    evaluations = {c.output / "metrics.json" for _, c in jobs if hasattr(c, "weights")}
    report = jobs[-1][1]
    assert evaluations == set(report.table2 + report.table3)
    assert report.table1 == [args.runs / "table1/table1.csv"]
    assert all(".npz" not in " ".join(cmd.args) for cmd in commands)


def test_recipe_can_reuse_existing_stems() -> None:
    args = recipe.parse_args(["--no-vocals", "supplied"])
    plan = list(recipe.steps(args))
    assert not any("--save-no-vocals" in cmd.args for cmd in plan)
    assert sum("supplied" in cmd.args for cmd in plan) == 5


def test_markdown_is_exclusive_and_nonexecuting(tmp_path: Path) -> None:
    target = tmp_path / "manual.md"
    values = ["--shell", "powershell", "--data", "it'$data (a)", "--output", str(target)]
    recipe.main(values)
    assert list(tmp_path.iterdir()) == [target]
    contents = target.read_text(encoding="utf8")
    assert "'it''$data (a)" in contents
    assert contents.count("$env:PYTHONHASHSEED") == 35
    with pytest.raises(FileExistsError):
        recipe.main(values)
    with pytest.raises(SystemExit):
        recipe.parse_args(["--output", "run.ps1"])
    with pytest.raises(ValueError):
        recipe.render(recipe.parse_args(["--audio", "invalid\nvalue"]))


def test_bash_quotes_user_paths() -> None:
    args = recipe.parse_args(["--shell", "bash", "--data", "a'b $c; (d)"])
    doc = recipe.render(args)
    first = next(s for s in doc.splitlines() if s.startswith("python"))
    assert tuple(shlex.split(first)) == next(recipe.steps(args)).args


def test_restart_from_user_matrices() -> None:
    args = recipe.parse_args(["--start", "matrices", "--recomputed"])
    commands = [item for item in recipe.steps(args) if "--recomputed" in item.args]
    assert len(commands) == 8
    assert {item.args[2] for item in commands} == {"mnp.audit", "mnp.train", "mnp.evaluate"}
    for item in commands:
        assert _parse(item).recomputed
