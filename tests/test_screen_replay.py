"""NumPy-only screening should need neither model libraries nor original features."""

from pathlib import Path

import numpy as np
import pytest

from mnp.screen_replay import calculate, confusion_f1, replay


def test_predicted_only_classes_count() -> None:
    counts = np.array([[1, 0, 1], [0, 0, 0], [0, 0, 0]])
    assert confusion_f1(counts) == pytest.approx(1 / 3)


@pytest.mark.parametrize(
    "array", [np.array([1, 2]), np.array([[-1]]), np.zeros((2, 2)), np.ones((1, 2))]
)
def test_invalid_confusion(array: np.ndarray) -> None:
    with pytest.raises(ValueError):
        confusion_f1(array)


def test_correct_test_class_counts() -> None:
    label = np.array([1, 0, 0, 1])
    cu = np.array([True, True, False, False])
    counts = np.diag([0, 0, 0, 4914, 0, 4905, 4444, 4444, 4445, 4444, 4443, 4447])
    assert calculate(label, cu, label.astype(float), counts) == (0.0, 0.0, 1.0)
    with pytest.raises(ValueError, match="confusion"):
        calculate(label, cu, label.astype(float), counts + 1)
    with pytest.raises(ValueError, match="score"):
        calculate(label, cu, np.full(4, np.nan), counts)


def test_partial_sets_fail_closed(tmp_path: Path) -> None:
    np.savez(tmp_path / "bad.npz", label=np.zeros(8))
    with pytest.raises(ValueError, match="Incomplete"):
        replay(tmp_path / "bad.npz")
