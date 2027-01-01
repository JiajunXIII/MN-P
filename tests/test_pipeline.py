"""Failure cases at the boundaries between the paper split, features and checkpoints."""

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from mnp.data import Inputs, Row, sha256
from mnp.evaluate import summarize
from mnp.extract import process_batches
from mnp.train import epoch_order, subset
from mnp.weights import check_metadata


def test_seed_mean_requires_all_seeds() -> None:
    records = {3407: {"eer": 1.0}, 3411: {"eer": 2.0}}
    assert summarize({"m0": records}) == {}
    assert summarize({"m0": {**records, 3417: {"eer": 3.0}}}) == {"m0": {"eer": 2.0}}


def test_train_order_is_a_permutation_and_changes() -> None:
    order = epoch_order(50758, 3407, 1)
    assert sorted(order) == list(range(50758))
    assert order == epoch_order(50758, 3407, 1)
    assert order != epoch_order(50758, 3407, 2)
    with pytest.raises(ValueError):
        epoch_order(5, 3407, 0)
    with pytest.raises(ValueError):
        subset(Inputs([], np.zeros((0, 127))), "test", True)


def test_untrusted_manifest_hash_not_authoritative(tmp_path: Path) -> None:
    (tmp_path / "manifest.csv").write_text("not the published split", encoding="utf-8")
    digest = sha256(tmp_path / "manifest.csv")
    (tmp_path / "inputs.json").write_text(json.dumps({"manifest.csv": digest}), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        Inputs.load(tmp_path)


@pytest.mark.parametrize("threshold", [float("inf"), -0.1, 1.001, np.nan])
def test_invalid_threshold(threshold: float) -> None:
    with pytest.raises(ValueError):
        check_metadata(threshold, (np.zeros(127, np.float32), np.ones(127, np.float32)))


@pytest.mark.parametrize("std", [np.ones(13), np.full(127, np.inf), np.zeros(127)])
def test_invalid_stats(std: np.ndarray) -> None:
    with pytest.raises(ValueError):
        check_metadata(0.5, (np.zeros(127, np.float32), std.astype(np.float32)))


def test_resume_extraction(tmp_path: Path) -> None:
    rows = [Row(i, f"{i}.wav", "train", i, "train_dev") for i in range(2)]
    (tmp_path / "manifest.csv").write_text("fixture\n", encoding="utf-8")
    audio = np.random.default_rng(3407).normal(0, 0.01, 64000).astype(np.float32)
    sf.write(tmp_path / "0.wav", audio, 16000)
    identity = torch.nn.Identity()
    with pytest.raises(sf.LibsndfileError):
        process_batches(rows, tmp_path, tmp_path, identity, "cpu", 1, False)
    assert not (tmp_path / "inputs.json").exists()
    assert json.loads((tmp_path / "progress.json").read_text(encoding="utf-8"))["next"] == 1
    sf.write(tmp_path / "1.wav", audio, 16000)
    with pytest.raises(ValueError):
        process_batches(rows, tmp_path, tmp_path, identity, "cpu", 2, True)
    partial = np.load(tmp_path / "b2.npy", mmap_mode="r+", allow_pickle=False)
    old = partial[0, 0].copy()
    partial[0, 0] += 1
    partial.flush()
    with pytest.raises(ValueError, match="Completed B2"):
        process_batches(rows, tmp_path, tmp_path, identity, "cpu", 1, True)
    partial[0, 0] = old
    partial.flush()
    process_batches(rows, tmp_path, tmp_path, identity, "cpu", 1, True)
    values = np.load(tmp_path / "b2.npy")
    np.testing.assert_array_equal(values[0], values[1])
    assert (
        json.loads((tmp_path / "inputs.json").read_text(encoding="utf-8"))["source"] == "recomputed"
    )
    with pytest.raises(FileExistsError):
        process_batches(rows, tmp_path, tmp_path, identity, "cpu", 1, True)
