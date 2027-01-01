"""Cross-table checks use only synthetic row labels and small NumPy arrays."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from mnp.audit import audit_selection, bundle_identity
from mnp.data import Inputs, Row
from mnp.screening import FORMAT


def test_check_selected_feature_values_and_label_alignment() -> None:
    matrix = np.arange(5 * 127, dtype=np.float32).reshape(5, 127)
    rows = [Row(i, f"row{i}.wav", "train", 0, "train_dev") for i in (3, 2, 4)]
    inputs = Inputs(rows, matrix[[3, 2, 4]], "a" * 64)
    result = audit_selection(rows, inputs, matrix)
    assert result["counts"] == {"train": 3}
    assert result["aligned_rows"] == 3
    with pytest.raises(ValueError, match="roster"):
        audit_selection(rows[::-1], inputs, matrix)
    with pytest.raises(ValueError, match="Misaligned"):
        audit_selection(rows, replace(inputs, b2=inputs.b2[::-1]), matrix)
    with pytest.raises(ValueError, match="Missing"):
        audit_selection(rows, replace(inputs, b2=None), matrix)


def test_head_bundle_must_cover_the_selected_matrices(tmp_path: Path) -> None:
    path = tmp_path / "screening.safetensors"
    save_file({"test.rows": np.arange(2)}, str(path), metadata={FORMAT: "{}"})
    with pytest.raises(ValueError, match="digests disagree"):
        bundle_identity(path, {"changed": "0" * 64})
