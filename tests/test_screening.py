"""Table 1 uses a distinct codec subset and a closed-set fake-source task."""

from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from mnp.data import sha256
from mnp.screening import (
    Probe,
    closed_class,
    feature_path,
    macro_f1,
    open_features,
    screen,
    validate_probe,
)
from mnp.screening import TestSet as ScreeningRows


def test_closed_set_mapping() -> None:
    assert closed_class("A16") == 3
    assert closed_class("A19") == 5
    assert closed_class("F06") == 11
    for excluded in ("A07", "A04", "F07", "L1", "L2", "real"):
        assert closed_class(excluded) == -1


def test_macro_includes_predicted_only_classes() -> None:
    # Class 0 has F1=2/3. Class 2 has F1=0. Absent class 1 is ignored.
    assert macro_f1(np.array([0, 0]), np.array([0, 2])) == pytest.approx(1 / 3)


def test_fingerprint_detects_equal_count_row_swaps() -> None:
    rows = ScreeningRows(
        rows=np.array([7, 8], dtype=np.int32),
        label=np.array([0, 1], dtype=np.int8),
        cu=np.array([True, False]),
        source=np.array([-1, 6], dtype=np.int8),
    )
    original = rows.fingerprint()
    for column in (rows.rows, rows.label, rows.cu, rows.source):
        column[:] = column[::-1]
        assert rows.fingerprint() != original
        column[:] = column[::-1]
        assert rows.fingerprint() == original


def test_nested_or_flat_features_and_tamper_check(tmp_path: Path) -> None:
    path = tmp_path / "features_archive" / "b1_lfcc" / "b1_lfcc.npy"
    path.parent.mkdir(parents=True)
    np.save(path, np.zeros((2, 2), dtype=np.float32))
    assert feature_path(tmp_path, "b1_lfcc") == path
    with pytest.raises(ValueError, match="SHA-256"):
        open_features(path, 120, "0" * 64)
    with pytest.raises(ValueError, match="shape"):
        open_features(path, 120, sha256(path))
    flat = tmp_path / "b1_lfcc.npy"
    np.save(flat, np.ones((2, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="ambiguous"):
        feature_path(tmp_path, "b1_lfcc")


def _probe() -> Probe:
    return Probe(
        fill_values=torch.ones(1),
        mean=torch.ones(1),
        std=torch.ones(1),
        binary_weight=torch.tensor([[1.0]]),
        binary_bias=torch.zeros(1),
        source_weight=torch.arange(12.0).reshape(12, 1),
        source_bias=torch.zeros(12),
    )


def test_pooled_stats_and_source_mask() -> None:
    # The gap represents a training row which must never enter the evaluation.
    rows = ScreeningRows(
        rows=np.array([0, 2, 3, 4]),
        label=np.array([0, 1, 1, 0]),
        cu=np.array([True, True, False, False]),
        source=np.array([-1, -1, 11, -1]),
    )
    raw = np.array([[0.0], [1e6], [3.0], [2.0], [np.nan]], dtype=np.float32)
    probe = _probe()
    validate_probe(probe, 1)
    assert probe.evaluate(raw, rows, torch.device("cpu")) == (0.0, 0.0, 1.0)
    assert np.isnan(raw[-1, 0])


def test_invalid_stats_rejected() -> None:
    probe = _probe()
    probe.std.zero_()
    with pytest.raises(ValueError, match="std"):
        validate_probe(probe, 1)


def test_main_test_set_is_not_screening() -> None:
    rows = ScreeningRows(
        rows=np.arange(39_996, dtype=np.int32),
        label=np.zeros(39_996, dtype=np.int8),
        cu=np.zeros(39_996, dtype=bool),
        source=np.full(39_996, -1, dtype=np.int8),
    )
    with pytest.raises(ValueError, match="190,845"):
        rows.validate()


def test_other_checkpoint_rejected(tmp_path: Path) -> None:
    path = tmp_path / "model.safetensors"
    save_file({"weight": torch.tensor([1.0])}, str(path))
    with pytest.raises(ValueError, match="version"):
        screen(path, tmp_path, torch.device("cpu"))
