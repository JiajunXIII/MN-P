"""Data-only tests. No optimizer, fitting, backbone or training is needed here."""

import json
from pathlib import Path

import numpy as np
import pytest

from mnp import matrices, splits
from mnp.data import PAPER_FILES, Inputs, Row, sha256
from mnp.protocol import B2_NAME, RUNTIME_SHA256
from mnp.roster import Record


def _matrix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, dict]:
    path = tmp_path / f"{B2_NAME}.npy"
    np.save(path, np.arange(5 * 127, dtype=np.float32).reshape(5, 127))
    monkeypatch.setattr(matrices, "NORMAL_COUNT", 5)
    return path, {
        "schema": "mnp-features-v1",
        "rows": 5,
        "feature_dim": 127,
        "shape": [5, 127],
        "dtype": "float32",
        "runtime_sha256": RUNTIME_SHA256,
        "feature_sha256": sha256(path),
        "smoke": False,
        "space_name": B2_NAME,
    }


@pytest.mark.parametrize(
    ("key", "wrong"),
    [
        ("runtime_sha256", "0" * 64),
        ("smoke", True),
        ("space_name", "b2_demucs_vocals_fp_normal"),
        ("shape", [1, 127]),
        ("feature_sha256", "deadbeef"),
        ("dtype", "float64"),
        ("feature_dim", 128),
        ("schema", "unsupported"),
        ("rows", 6),
    ],
)
def test_reject_wrong_matrix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str, wrong: object
) -> None:
    path, meta = _matrix(tmp_path, monkeypatch)
    path.with_suffix(".json").write_text(json.dumps({**meta, key: wrong}), encoding="utf8")
    with pytest.raises(ValueError):
        matrices.load_b2_matrix(path, RUNTIME_SHA256)


def test_recomputed_rows_follow_manifest_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, meta = _matrix(tmp_path, monkeypatch)
    path.with_suffix(".json").write_text(json.dumps(meta), encoding="utf8")
    rows = [
        Record(k, f"r{k}.wav", "train", 1, "train_dev", "codecfake", "codec", "F01", k, "p1")
        for k in (4, 1, 3)
    ]
    manifest = tmp_path / "inputs/manifest.csv"
    monkeypatch.setitem(PAPER_FILES, "manifest.csv", splits.manifest_digest(rows))
    splits.write_inputs(manifest, rows, path)
    assert sha256(manifest) == PAPER_FILES["manifest.csv"]
    assert json.loads((manifest.parent / "inputs.json").read_text())["source"] == "recomputed"
    values = np.load(manifest.parent / "b2.npy", allow_pickle=False)
    np.testing.assert_array_equal(values, np.load(path)[[4, 1, 3]])
    with pytest.raises(FileExistsError):
        splits.write_inputs(manifest, rows, path)


def test_reject_missing_or_changed_sidecar(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path, meta = _matrix(tmp_path, monkeypatch)
    with pytest.raises(ValueError):
        matrices.load_b2_matrix(path, RUNTIME_SHA256)
    path.with_suffix(".json").write_text(json.dumps(meta), encoding="utf8")
    assert matrices.load_b2_matrix(path, RUNTIME_SHA256).shape == (5, 127)
    with path.open("ab") as f:
        f.write(b"tampered")
    with pytest.raises(ValueError):
        matrices.load_b2_matrix(path, RUNTIME_SHA256)


def test_m0_manifest_has_no_residual(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [Row(2, "file.wav", "train", 1, "train_dev")]
    monkeypatch.setattr("mnp.data.load_manifest", lambda _: rows)
    assert Inputs.from_manifest(tmp_path / "manifest.csv").b2 is None
    assert not Inputs.from_manifest(tmp_path / "manifest.csv").feature_hash


def test_recomputed_flag_accepts_identical_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = [Row(2, "fake.wav", "train", 1, "train_dev")]
    monkeypatch.setattr("mnp.data.read_rows", lambda _: rows)
    monkeypatch.setattr("mnp.data.check_paper_split", lambda _: None)
    monkeypatch.setattr("mnp.data.check_b2", lambda _: None)
    (tmp_path / "manifest.csv").write_bytes(b"checked")
    np.save(tmp_path / "b2.npy", np.zeros((1, 127), dtype=np.float32))
    for key in PAPER_FILES:
        monkeypatch.setitem(PAPER_FILES, key, sha256(tmp_path / key))
    (tmp_path / "inputs.json").write_text(json.dumps(PAPER_FILES), encoding="utf8")
    assert Inputs.load(tmp_path, recomputed=True).feature_hash == PAPER_FILES["b2.npy"]
    with (tmp_path / "b2.npy").open("ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(ValueError, match="SHA-256"):
        Inputs.load(tmp_path, recomputed=True)
