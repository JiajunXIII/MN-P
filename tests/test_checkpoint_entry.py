"""Exercise the offline checkpoint entry point without loading models or running children."""

from __future__ import annotations

import ast
import hashlib
import subprocess
from pathlib import Path
from runpy import run_path
from typing import Any

import pytest

SOURCE = Path(__file__).resolve().parents[1]
ENTRY = run_path(str(SOURCE / "tools/evaluate_checkpoints.py"))
MAIN = ENTRY["main"]
SHA = ENTRY["expected_files"]


def _write(path: Path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(data)
    return hashlib.sha256(data).hexdigest()


def _source_value(module: str, variable: str) -> Any:
    tree = ast.parse((SOURCE / "src/mnp" / module).read_text(encoding="utf8"))
    return next(
        ast.literal_eval(n.value)
        for n in tree.body
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == variable
    )


def test_digests_match_package() -> None:
    assert ENTRY["XLSR_HASHES"] == _source_value("weights.py", "XLSR_HASHES")
    assert ENTRY["SEEDS"] == _source_value("protocol.py", "SEEDS")
    assert ENTRY["MAIN_SYSTEMS"] == _source_value("protocol.py", "MAIN_SYSTEMS")
    assert ENTRY["BASELINE_SYSTEMS"] == _source_value("protocol.py", "BASELINE_SYSTEMS")
    assert len(SHA("mn-p-aasist")) == 6
    assert len(SHA("table1")) == 13
    assert len(SHA("table2")) == 27
    assert len(SHA("table3-mns")) == 6
    assert len(SHA("all")) == 46
    assert all("scores" not in name and "small" not in name for name in SHA("all"))


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    ran: list[list[str]] = []

    def fake_run(args: list[str], **kwargs: Any) -> None:
        assert kwargs["check"] and not kwargs.get("shell")
        assert kwargs["env"]["HF_HUB_OFFLINE"] == "1"
        assert kwargs["env"]["PYTHONPATH"] == str(SOURCE / "src")
        assert kwargs["cwd"] == SOURCE / "src"
        ran.append(args[args.index("-m") + 1 :])

    monkeypatch.setattr(subprocess, "run", fake_run)
    return ran


def _assets(
    monkeypatch: pytest.MonkeyPatch,
    root: Path,
    task: str,
    *,
    xlsr: Path | None = None,
    unsafe: str | None = None,
) -> None:
    expected = {}
    for name in SHA(task):
        data = b"synthetic"
        if name.endswith(".csv"):
            extra = "2,not_required.wav,train,1,train_dev\n" if "manifest" in name else ""
            wav = unsafe or "corpus/test/clip.wav"
            data = (f"id,path,split,label,bucket\n1,{wav},test,0,vocoder_eval\n{extra}").encode()
        expected[name] = _write(root / name, data)
    monkeypatch.setitem(MAIN.__globals__, "expected_files", lambda _: expected)
    if task != "table1":
        enc = xlsr or root / "models/xlsr"
        checks = {name: _write(enc / name, b"encoder") for name in ENTRY["XLSR_HASHES"]}
        monkeypatch.setitem(MAIN.__globals__, "XLSR_HASHES", checks)
        _write(root / "data/fixed_4s_16k/corpus/test/clip.wav", b"original")
    if task in ("all", "table3-mns"):
        _write(root / "data/no_vocals/corpus/test/clip.wav", b"residual")


@pytest.mark.parametrize(
    ("task", "modules"),
    [
        ("mn-p-aasist", ["mnp.evaluate"]),
        ("table1", ["mnp.screening"]),
        ("table2", ["mnp.evaluate", "mnp.baselines", "mnp.collect"]),
        ("table3-mns", ["mnp.ablation"]),
        ("all", ["mnp.screening", "mnp.evaluate", "mnp.baselines", "mnp.ablation", "mnp.collect"]),
    ],
)
def test_task_specific_inputs_and_commands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    calls: list[list[str]],
    task: str,
    modules: list[str],
) -> None:
    root = tmp_path / "local cache"
    output = tmp_path / "new results"
    enc = tmp_path / "external encoder"
    _assets(monkeypatch, root, task, xlsr=enc)
    args = ["--task", task, "--root", str(root), "--xlsr", str(enc), "--device", "cuda"]
    before = set(tmp_path.rglob("*"))
    assert MAIN([*args, "--check-only"]) == 0
    assert not calls and set(tmp_path.rglob("*")) == before
    assert MAIN([*args, "--output", str(output)]) == 0
    assert output.is_dir()
    assert [c[0] for c in calls] == modules
    for command in calls:
        assert not {"train", "--smoke", "--resume", "--demucs", "--recomputed"} & set(command)
        if command[0] != "mnp.collect":
            assert command[command.index("--device") + 1] == "cuda"
        if command[0] in ("mnp.evaluate", "mnp.baselines", "mnp.ablation"):
            assert command[command.index("--xlsr") + 1] == str(enc)
        if command[0] == "mnp.baselines":
            assert command[1] == "evaluate" and "--manifest" in command
        if command[0] in ("mnp.evaluate", "mnp.baselines"):
            weights = [x for x in command if x.endswith(".safetensors")]
            assert len(set(weights)) == (3 if task == "mn-p-aasist" else 12)
            if task == "mn-p-aasist":
                assert all("mn-p-aasist-" in name for name in weights)
        if command[0] == "mnp.ablation":
            assert "--no-vocals" in command and str(output / "mn-s.json") in command
        if command[0] == "mnp.collect":
            assert "--table3" not in command and ("--table1" in command) == (task == "all")
            assert str(output / "main/metrics.json") in command
            assert str(output / "baselines/metrics.json") in command


@pytest.mark.parametrize(
    "name",
    [
        "assets/weights/mn-p-aasist-3407.safetensors",
        "assets/inputs/b2.npy",
        "assets/inputs/manifest.csv",
        "assets/inputs/inputs.json",
        "assets/ablation/test-3417.csv",
        "assets/baselines/fad-3407.safetensors",
        "assets/screening/screening.safetensors",
        "data/features/b1_lfcc.npy",
        "models/xlsr/pytorch_model.bin",
        "models/xlsr/config.json",
    ],
)
def test_tampering_never_launches_a_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[list[str]], name: str
) -> None:
    root, out = tmp_path / "root", tmp_path / "out"
    _assets(monkeypatch, root, "all")
    with (root / name).open("ab") as handle:
        handle.write(b"edited")
    assert MAIN(["--task", "all", "--root", str(root), "--output", str(out)]) == 1
    assert not calls and not out.exists()


@pytest.mark.parametrize("unsafe", ["../../bad.wav", "C:/bad.wav", "/bad.wav", "a\\bad.wav"])
def test_unsafe_audio_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[list[str]], unsafe: str
) -> None:
    _assets(monkeypatch, tmp_path, "table3-mns", unsafe=unsafe)
    assert MAIN(["--task", "table3-mns", "--root", str(tmp_path), "--check-only"]) == 1
    assert not calls


@pytest.mark.parametrize(
    "target", ["data/fixed_4s_16k/corpus/test/clip.wav", "data/no_vocals/corpus/test/clip.wav"]
)
def test_missing_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[list[str]], target: str
) -> None:
    _assets(monkeypatch, tmp_path, "all")
    is_file = Path.is_file
    monkeypatch.setattr(Path, "is_file", lambda p: p != tmp_path / target and is_file(p))
    assert MAIN(["--task", "all", "--root", str(tmp_path), "--check-only"]) == 1
    assert not calls


def test_missing_args_and_existing_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[list[str]]
) -> None:
    _assets(monkeypatch, tmp_path, "table1")
    with pytest.raises(SystemExit):
        MAIN(["--task", "table1"])
    with pytest.raises(SystemExit):
        MAIN(["--check-only"])
    assert MAIN(["--root", str(tmp_path), "--task", "table1", "--output", str(tmp_path)]) == 1
    assert not calls


@pytest.mark.parametrize(
    "relative",
    [
        "assets/weights/mn-p-aasist-3407.safetensors",
        "models/xlsr",
        "data/no_vocals",
        "data/no_vocals/corpus/test/clip.wav",
    ],
)
def test_reject_link_outside_requested_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[list[str]], relative: str
) -> None:
    root = tmp_path / "input"
    _assets(monkeypatch, root, "all")
    resolve = Path.resolve

    def redirect(path: Path, strict: bool = False) -> Path:
        if path == root / relative:
            return tmp_path / "outside"
        return resolve(path, strict=strict)

    monkeypatch.setattr(Path, "resolve", redirect)
    assert MAIN(["--task", "all", "--root", str(root), "--check-only"]) == 1
    assert not calls


def test_require_distinct_residual_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[list[str]]
) -> None:
    _assets(monkeypatch, tmp_path, "table3-mns")
    resolve = Path.resolve

    def redirect(path: Path, strict: bool = False) -> Path:
        if path == tmp_path / "data/no_vocals":
            return tmp_path / "data/fixed_4s_16k"
        return resolve(path, strict=strict)

    monkeypatch.setattr(Path, "resolve", redirect)
    assert MAIN(["--task", "table3-mns", "--root", str(tmp_path), "--check-only"]) == 1
    assert not calls


@pytest.mark.parametrize("folder", ["b1_lfcc", "features_old/b1_lfcc"])
def test_conflicting_matrix_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[list[str]], folder: str
) -> None:
    _assets(monkeypatch, tmp_path, "table1")
    _write(tmp_path / "data/features" / folder / "b1_lfcc.npy", b"synthetic")
    assert MAIN(["--task", "table1", "--root", str(tmp_path), "--check-only"]) == 1
    assert not calls


def test_failed_command_stops_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[list[str]]
) -> None:
    _assets(monkeypatch, tmp_path, "all")

    def fail(args: list[str], **kwargs: Any) -> None:
        calls.append(args)
        raise subprocess.CalledProcessError(4, args)

    monkeypatch.setattr(subprocess, "run", fail)
    out = tmp_path / "output"
    assert MAIN(["--task", "all", "--root", str(tmp_path), "--output", str(out)]) == 1
    assert len(calls) == 1 and "mnp.screening" in calls[0]


def test_check_only_output_argument_never_allocates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[list[str]]
) -> None:
    _assets(monkeypatch, tmp_path, "mn-p-aasist")
    out = tmp_path / "preflight report"
    opts = ["--task", "mn-p-aasist", "--root", str(tmp_path), "--output", str(out)]
    assert MAIN([*opts, "--check-only"]) == 0
    assert not out.exists() and not calls
