"""Exercise commit boundaries with byte strings and a JSON stand-in for torch.save."""

import json
from pathlib import Path

import pytest

from mnp import checkpoint_io as io
from mnp.data import sha256


@pytest.fixture
def simulated_save(monkeypatch: pytest.MonkeyPatch) -> None:
    def save_json(value: dict, path: Path) -> None:
        path.write_text(json.dumps(value), encoding="utf8")

    monkeypatch.setattr(io.torch, "save", save_json)


@pytest.mark.usefixtures("simulated_save")
@pytest.mark.parametrize("previous", [True, False])
def test_interrupted_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, previous: bool
) -> None:
    best = tmp_path / io.BEST
    if previous:
        best.write_bytes(b"older")
    staged = tmp_path / io.PENDING
    staged.write_bytes(b"new")
    original = Path.replace

    def interrupt(path: Path, target: Path) -> Path:
        if path == staged:
            raise OSError("simulated interruption after commit")
        return original(path, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt)
        with pytest.raises(OSError, match="after commit"):
            io.commit_progress(tmp_path, {"history": [{"improved": True}]}, improved=True)
    assert best.exists() == previous
    state = json.loads((tmp_path / "latest.pt").read_text("utf8"))
    assert state["best_sha256"] == sha256(staged)
    assert io.committed_best(tmp_path, state).read_bytes() == b"new"
    assert io.committed_best(tmp_path, state) == best
    assert not staged.exists()


@pytest.mark.usefixtures("simulated_save")
def test_uncommitted_and_tampered_data(tmp_path: Path) -> None:
    best = tmp_path / io.BEST
    best.write_bytes(b"old")
    io.commit_progress(tmp_path, {"history": [{"epoch": 1}]})
    old = json.loads((tmp_path / "latest.pt").read_text("utf8"))
    candidate = tmp_path / io.PENDING
    candidate.write_bytes(b"new")
    assert io.committed_best(tmp_path, old).read_bytes() == b"old"
    current = {"previous_best_sha256": sha256(best), "best_sha256": sha256(candidate)}
    best.write_bytes(b"foreign")
    with pytest.raises(ValueError, match="best checkpoint"):
        io.committed_best(tmp_path, current)
    assert best.read_bytes() == b"foreign"
    best.write_bytes(b"old")
    candidate.write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="best checkpoint"):
        io.committed_best(tmp_path, current)
    assert best.read_bytes() == b"old"


@pytest.mark.usefixtures("simulated_save")
def test_initial_batch_and_first_publication(tmp_path: Path) -> None:
    io.commit_progress(tmp_path, {"history": [], "batch": 2})
    early = json.loads((tmp_path / "latest.pt").read_text("utf8"))
    assert early["best_sha256"] is None
    with pytest.raises(ValueError, match="requires a best"):
        io.commit_progress(tmp_path, {"history": [{"epoch": 1}]})
    (tmp_path / io.PENDING).write_bytes(b"first")
    io.commit_progress(tmp_path, {"history": [{"epoch": 1}]}, improved=True)
    assert (tmp_path / io.BEST).read_bytes() == b"first"
    assert json.loads((tmp_path / "history.json").read_text("utf8")) == [{"epoch": 1}]
