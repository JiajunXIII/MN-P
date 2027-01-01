"""Contract tests for the pooled view and the paper split."""

from pathlib import Path

import numpy as np
import pytest
import torch

from mnp.data import fit_stats, read_rows, standardize
from mnp.model import CrossViewGate, Head, TokenLevelMoEF
from mnp.weights import load_head, save_head


@pytest.mark.fitting
def test_fit_uses_only_train_and_floors_constant_columns() -> None:
    train = np.tile(np.array([[1, 7], [3, 7]], dtype=np.float32), (1, 64))[:, :127]
    mu, std = fit_stats(train)
    np.testing.assert_array_equal(mu[:2], [2, 7])
    np.testing.assert_array_equal(std[:2], [1, 1])
    dev = train[:1].copy()
    dev[0, 0] = 9
    np.testing.assert_array_equal(standardize(dev, mu, std)[0, :2], [7, 0])
    train[0, 0] = np.nan
    with pytest.raises(ValueError):
        fit_stats(train)


@pytest.mark.parametrize("bad", ["../a.wav", "C:/a.wav", "/a.wav", "dir/../file.wav", "x\\y.wav"])
def test_reject_escape(tmp_path: Path, bad: str) -> None:
    f = tmp_path / "manifest.csv"
    f.write_text(f"id,path,split,label,bucket\n0,{bad},train,1,train_dev\n", encoding="utf8")
    with pytest.raises(ValueError, match="path"):
        read_rows(f)


def test_duplicate_row_id(tmp_path: Path) -> None:
    f = tmp_path / "manifest.csv"
    f.write_text(
        "id,path,split,label,bucket\n0,x.wav,train,1,train_dev\n0,y.wav,dev,0,train_dev\n",
        encoding="utf8",
    )
    with pytest.raises(ValueError, match="duplicate"):
        read_rows(f)


def test_routing_and_broadcast() -> None:
    moe = TokenLevelMoEF(2, 8, 2, 5, 2, False).eval()
    layers = torch.randn(2, 2, 7, 8)
    fused = moe(layers, layers[:, -1])
    assert (fused["expert_weights"].count_nonzero(dim=1) == 2).all()
    torch.testing.assert_close(fused["expert_weights"].sum(1), torch.ones(14))
    gate = CrossViewGate(8, 4, 0)
    seq, view = fused["fused_sequence"], torch.randn(2, 8)
    out = gate(seq, view)
    w = out["cross_view_weights"]
    torch.testing.assert_close(
        out["fused_sequence"], w[:, 0, None, None] * seq + w[:, 1, None, None] * view[:, None, :]
    )


def test_portable_head_roundtrip(tmp_path: Path) -> None:
    head = Head("mn-p-aasist")
    path = tmp_path / "test.safetensors"
    stats = (np.zeros(127, dtype=np.float32), np.ones(127, dtype=np.float32))
    save_head(path, head, 3407, 0.71, stats)
    package = load_head(path)
    assert package.seed == 3407 and package.threshold == 0.71
    assert package.head.name == "mn-p-aasist"
    for key, tensor in head.state_dict().items():
        assert torch.equal(tensor, package.head.state_dict()[key])
    assert not any(k.startswith("ssl.") for k in head.state_dict())
