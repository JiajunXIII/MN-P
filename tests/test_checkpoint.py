"""Guard training smoke, resume identity and paper evaluation boundaries."""

from pathlib import Path

import numpy as np
import pytest
import torch

from mnp.data import Inputs, Row
from mnp.evaluate import load_detectors
from mnp.model import Head
from mnp.train import Training, checkpoint, resume_run
from mnp.weights import load_head, save_head


@pytest.mark.fitting
def test_smoke_cannot_produce_reported_metrics(tmp_path: Path) -> None:
    head = Head("m0-nes2net")
    path = tmp_path / "smoke.safetensors"
    stats = (np.zeros(127, np.float32), np.ones(127, np.float32))
    save_head(path, head, 3407, 0.23, stats, smoke=True)
    inputs = Inputs(
        [Row(1, "example.wav", "train", 1, "train_dev")], np.zeros((1, 127), np.float32)
    )
    assert load_head(path).smoke
    with pytest.raises(ValueError, match="restricted"):
        load_detectors([path], inputs, "cpu")
    assert len(load_detectors([path], inputs, "cpu", smoke=True)) == 1


@pytest.mark.fitting
def test_resume_rejects_replaced_best(tmp_path: Path) -> None:
    cfg = Training("m0-aasist", 3407, False)
    head = Head(cfg.system)
    path = tmp_path / "best.safetensors"
    save_head(path, head, cfg.seed, 0.5, (np.zeros(127, np.float32), np.ones(127, np.float32)))
    optimizer = torch.optim.AdamW(head.parameters())
    history = [{"improved": True, "threshold": 0.5}]
    checkpoint(tmp_path, cfg, head, optimizer, history, "cpu")
    assert resume_run(tmp_path, cfg, head, optimizer, "cpu") == history
    with path.open("ab") as handle:
        handle.write(b"modified")
    with pytest.raises(ValueError, match="best checkpoint"):
        resume_run(tmp_path, cfg, head, optimizer, "cpu")
