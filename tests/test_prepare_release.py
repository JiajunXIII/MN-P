"""Exercise Hub file selection and safe assembly with synthetic local payloads only."""

from __future__ import annotations

import hashlib
import stat
import zipfile
from dataclasses import dataclass
from pathlib import Path
from runpy import run_path

import pytest

SOURCE = Path(__file__).resolve().parents[1]
ENTRY = run_path(str(SOURCE / "tools/prepare_release.py"))
MAIN = ENTRY["main"]
SELECTION = ENTRY["_wanted"]
WAV = ENTRY["WAV_MANIFEST"]
FORMAT_BYTES = ENTRY["WAV_BYTES"]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write(file: Path, data: bytes) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("xb") as stream:
        stream.write(data)


def _catalog(file: Path, entries: dict[str, str]) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(
        "".join(f"{digest}  {name}\n" for name, digest in sorted(entries.items())),
        encoding="utf-8-sig",
    )


@dataclass(frozen=True)
class Inputs:
    dataset: Path
    model: Path
    protocol: Path
    output: Path
    plain: dict[str, str]
    waves: dict[str, str]

    def args(self, task: str = "all", *, model: bool = True) -> list[str]:
        command = ["--dataset-dir", str(self.dataset), "--root", str(self.output), "--task", task]
        if model:
            command.extend(("--model-dir", str(self.model)))
        return command

    def pin(self, name: str) -> None:
        catalog = self.protocol / "hf-dataset.sha256"
        data = ENTRY["_entries"](catalog)
        data[name] = _sha((self.dataset / name).read_bytes())
        _catalog(catalog, data)


@pytest.fixture
def inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Inputs:
    model, dataset, protocol = (tmp_path / x for x in ("model", "dataset", "protocol"))
    plain, waves = {}, {}
    for source, target in (("model", model), ("dataset", dataset)):
        filename = f"hf-{source}.sha256"
        records = {}
        for name in ENTRY["_entries"](SOURCE / "protocol" / filename):
            if name.startswith("05-audio/"):
                continue
            content = (name + "\n").encode("ascii")
            _write(target / name, content)
            plain[name.split("/", 1)[1]] = records[name] = _sha(content)
        if source == "dataset":
            for corpus in ENTRY["CORPORA"]:
                for tag in ENTRY["TASKS"]["all"][1]:
                    subdir = "no_vocals" if tag == "table3-no-vocals" else "fixed_4s_16k"
                    rel = f"data/{subdir}/{corpus}/test/{tag}.wav"
                    val = (rel.encode("ascii") + b"\0" * FORMAT_BYTES)[:FORMAT_BYTES]
                    waves[rel] = _sha(val)
                    name = f"05-audio/{corpus}-{tag}.zip"
                    path = target / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED) as z:
                        z.writestr(rel, val)
                    records[name] = _sha(path.read_bytes())
            _catalog(dataset / WAV, waves)
            records[WAV] = _sha((dataset / WAV).read_bytes())
        _catalog(protocol / filename, records)
    scales = {
        key: (n, parts, 2 * sum(not p.endswith("vocals") for p in parts), 2 if residual else 0)
        for key, (n, parts, _, residual) in ENTRY["TASKS"].items()
    }
    monkeypatch.setitem(MAIN.__globals__, "PROTOCOL", protocol)
    monkeypatch.setitem(MAIN.__globals__, "TASKS", scales)
    return Inputs(dataset, model, protocol, tmp_path / "out with spaces", plain, waves)


def test_release_catalog_matches_runtime_contracts() -> None:
    verify = ENTRY["_entries"]
    protocol = SOURCE / "protocol"
    model = verify(protocol / "hf-model.sha256")
    dataset = verify(protocol / "hf-dataset.sha256")
    assert (len(model), len(dataset)) == (27, 41)
    assert WAV in dataset
    ready = {
        k.split("/", 1)[1]: m for k, m in (model | dataset).items() if not k.startswith("05-audio/")
    }
    assert len(ready) == 59
    for filename, folder in (
        ("assets.sha256", "assets/"),
        ("training-assets.sha256", "assets/"),
        ("matrices.sha256", "data/features/"),
    ):
        for name, digest in verify(protocol / filename).items():
            assert ready[folder + name] == digest
    expected = run_path(str(SOURCE / "tools/evaluate_checkpoints.py"))["expected_files"]
    for task in ("table1", "table2", "mn-p-aasist", "table3-mns"):
        assert expected(task) == {
            k.split("/", 1)[1]: v for k, v in (model | dataset).items() if SELECTION(k, task)
        }


@pytest.mark.parametrize(
    ("task", "plain", "count", "stems", "need_model"),
    [
        ("all", 59, 8, 2, True),
        ("mn-p-aasist", 6, 4, 0, True),
        ("table1", 13, 0, 0, False),
        ("table2", 27, 4, 0, True),
        ("table3-mns", 6, 6, 2, True),
        ("scores", 2, 0, 0, False),
        ("training", 11, 0, 0, False),
    ],
)
def test_assembly(
    inputs: Inputs, task: str, plain: int, count: int, stems: int, need_model: bool
) -> None:
    args = inputs.args(task, model=need_model)
    assert MAIN([*args, "--check-only"]) == 0
    assert not inputs.output.exists()
    assert MAIN(args) == 0
    created = [p for p in inputs.output.rglob("*") if p.is_file()]
    assert len(created) == plain + count
    assert sum("no_vocals" in p.parts for p in created) == stems
    before = {p: p.stat().st_mtime_ns for p in created}
    for path in created:
        name = path.relative_to(inputs.output).as_posix()
        assert _sha(path.read_bytes()) == (inputs.waves | inputs.plain)[name]
    assert MAIN(args) == 0
    assert before == {p: p.stat().st_mtime_ns for p in created}


def test_missing_or_corrupt_source_never_creates_target(inputs: Inputs) -> None:
    assert MAIN(inputs.args("table2", model=False)) != 0
    assert MAIN([*inputs.args(), "--model-dir", str(inputs.model / "absent")]) != 0
    (inputs.dataset / WAV).write_bytes(b"altered")
    assert MAIN(inputs.args("table3-mns")) != 0
    assert not inputs.output.exists()
    assert MAIN(inputs.args("scores", model=False)) == 0


def test_existing_target_conflict_precedes_all_writes(inputs: Inputs) -> None:
    path = inputs.output / max(inputs.waves)
    _write(path, b"preserve me")
    assert MAIN(inputs.args()) != 0
    assert path.read_bytes() == b"preserve me"
    assert [x for x in inputs.output.rglob("*") if x.is_file()] == [path]
    assert MAIN([*inputs.args(), "--check-only"]) == 0


def test_direct_file_hash_fails_before_any_copy(inputs: Inputs) -> None:
    payload = inputs.dataset / "02-scores/assets/scores/screening.npz"
    payload.write_bytes(b"corrupt")
    assert MAIN(inputs.args()) != 0
    assert not inputs.output.exists()
    assert MAIN(inputs.args("table1", model=False)) == 0


def test_corrupt_zip_rejected_by_trusted_digest(inputs: Inputs) -> None:
    path = inputs.dataset / "05-audio/codecfake-shared.zip"
    with path.open("ab") as f:
        f.write(b"changed but readable")
    assert MAIN(inputs.args("table2")) != 0
    assert not inputs.output.exists()


def test_merge_overlapping_subsets(inputs: Inputs) -> None:
    assert MAIN(inputs.args("table2")) == 0
    shared = inputs.output / "data/fixed_4s_16k/codecfake/test/shared.wav"
    before = shared.stat().st_mtime_ns
    assert MAIN(inputs.args("table3-mns")) == 0
    assert shared.stat().st_mtime_ns == before
    assert sum(1 for _ in inputs.output.rglob("*.wav")) == 8


def test_default_is_all_and_sources_may_live_under_downloads(inputs: Inputs) -> None:
    base = inputs.model.parent
    assert (
        MAIN(
            [
                "--model-dir",
                str(inputs.model),
                "--dataset-dir",
                str(inputs.dataset),
                "--root",
                str(base),
            ]
        )
        == 0
    )
    assert len(list((base / "data").rglob("*.wav"))) == 8
    assert len(list((base / "assets").rglob("*.safetensors"))) == 28


def test_reject_output_below_download(inputs: Inputs) -> None:
    target = inputs.dataset / "assembled"
    assert MAIN([*inputs.args(), "--root", str(target)]) != 0
    assert not target.exists()


@pytest.mark.parametrize(
    "value",
    ["", "/", "/test", "C:/file", "a\\b", "../file", "a/../b", "a/./b", "a//b", "CON.wav", "a."],
)
def test_bad_path(value: str) -> None:
    with pytest.raises(ValueError):
        ENTRY["_safe_name"](value)


@pytest.mark.parametrize("bad", ["duplicate", "bad_hash", "empty", "path"])
def test_bad_manifest(tmp_path: Path, bad: str) -> None:
    name = tmp_path / "checksums"
    line = _sha(b"data") + "  clip.wav\n"
    payload = {
        "duplicate": line + line.upper().replace(_sha(b"data").upper(), _sha(b"data")),
        "bad_hash": "0  clip.wav\n",
        "empty": "",
        "path": line.replace("clip.wav", "../clip.wav"),
    }[bad]
    _write(name, payload.encode("ascii"))
    with pytest.raises(ValueError):
        ENTRY["_entries"](name)


@pytest.mark.parametrize(
    "reason", ["content", "traversal", "symlink", "wrong_size", "unknown", "wrong_corpus", "empty"]
)
def test_invalid_archive_member(inputs: Inputs, reason: str) -> None:
    name = "05-audio/codecfake-shared.zip"
    path = inputs.dataset / name
    payload = b"x" * FORMAT_BYTES
    rel = "data/fixed_4s_16k/codecfake/test/shared.wav"
    if reason == "traversal":
        rel = "../../unsafe.wav"
    if reason == "unknown":
        rel = rel.replace("shared", "not-in-list")
    if reason == "wrong_corpus":
        rel = rel.replace("codecfake", "asvspoof2019_la")
    if reason == "wrong_size":
        payload = payload[:-1]
    info = zipfile.ZipInfo(rel)
    if reason == "symlink":
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(path, "w") as bundle:
        if reason != "empty":
            bundle.writestr(info, payload)
    inputs.pin(name)
    assert MAIN([*inputs.args(), "--check-only"]) != 0
    assert not inputs.output.exists()
    assert not (inputs.output.parent / "unsafe.wav").exists()


@pytest.mark.parametrize("direction", ["source", "target"])
def test_link_escape(inputs: Inputs, monkeypatch: pytest.MonkeyPatch, direction: str) -> None:
    original = Path.resolve
    rel = next(iter(inputs.plain))
    escape = inputs.output.parent / "escape"
    path = inputs.model / "01-model" / rel if direction == "source" else inputs.output / rel

    def stub(self: Path, strict: bool = False) -> Path:
        return escape if self == path else original(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", stub)
    assert MAIN(inputs.args()) != 0
    assert not inputs.output.exists() and not escape.exists()
