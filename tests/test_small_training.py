"""Model and checkpoint boundaries for fresh Table 3 runs."""

from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from mnp.data import Row, fit_stats
from mnp.small.batches import select_stats
from mnp.small.splits import SmallInputs
from mnp.small.states import Config, load_best, save_best


def test_only_bounded_settings_are_accepted() -> None:
    canonical = Config("mn-s", 3417, False, "", "no-vocals")
    assert canonical.batch_size == 4 and canonical.epochs == 10
    assert canonical.identity()["settings"]["residual"] == "no-vocals"
    with pytest.raises(ValueError, match="frozen"):
        Config("m0", 3407, False, "", "none", batch_size=8)
    with pytest.raises(ValueError, match="B2"):
        Config("mn-p", 3407, False, "", "none")
    with pytest.raises(ValueError, match="residual"):
        Config("mn-s", 3407, False, "", "none")


def test_original_and_separated_trees_must_differ(tmp_path: Path) -> None:
    import argparse

    from mnp.small.batches import residual_kind

    args = argparse.Namespace(audio=tmp_path, no_vocals=tmp_path, demucs=None)
    with pytest.raises(ValueError, match="different"):
        residual_kind(args, True)
    args.no_vocals = None
    assert residual_kind(args, False) == "none"


def test_evaluation_summary_counts_and_seeds() -> None:
    from mnp.small.evaluation import population

    labels = np.array([0, 1, 1, 0])
    cu = np.array([True, True, False, False])
    fields = population({3407: {"label": labels, "cu": cu}})
    assert fields == {
        "rows_per_seed": {3407: 4},
        "cu_rows_per_seed": {3407: 2},
        "fake_rows_per_seed": {3407: 2},
        "cu_fake_rows_per_seed": {3407: 1},
    }


@pytest.mark.fitting
def test_fit_on_train_only() -> None:
    data = np.arange(6, dtype=np.float32)[:, None].repeat(127, axis=1)
    rows = [
        Row(i, f"{i}.wav", split, i % 2, "train_dev")
        for i, split in enumerate(("train", "train", "dev", "dev", "test", "test"))
    ]
    data[2:] += 999
    observed = select_stats(SmallInputs(rows, data, "sha"), False)
    assert observed is not None
    np.testing.assert_array_equal(observed[0], fit_stats(data[:2])[0])
    np.testing.assert_array_equal(observed[1], fit_stats(data[:2])[1])
    assert select_stats(SmallInputs(rows, None, ""), False) is None


def test_reject_main_and_old_weights(tmp_path: Path) -> None:
    for fmt in ("mn-p-v1", "mn-s-v1"):
        path = tmp_path / (fmt + ".safetensors")
        save_file({"t": torch.zeros(2)}, str(path), metadata={"format": fmt})
        with pytest.raises(ValueError, match="fresh Table 3"):
            load_best(path, False)


def test_smoke_exclusion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mnp.small import states

    monkeypatch.setattr(states, "make_head", lambda name: torch.nn.Linear(2, 1))
    path = tmp_path / "head.safetensors"
    cfg = Config("m0", 3407, True, "", "none")
    save_best(path, torch.nn.Linear(2, 1), cfg, 0.46, None)
    assert load_best(path, True).cfg == cfg
    with pytest.raises(ValueError, match="smoke"):
        load_best(path, False)


def test_checkpoint_validates_threshold_and_stats(tmp_path: Path) -> None:
    path = tmp_path / "head.safetensors"
    cfg = Config("mn-p", 3407, False, "a" * 64, "none")
    with pytest.raises(ValueError, match="statistics"):
        save_best(path, torch.nn.Linear(2, 1), cfg, 0.26, None)
    stats = (np.zeros(127, np.float32), np.ones(127, np.float32))
    with pytest.raises(ValueError, match="threshold"):
        save_best(path, torch.nn.Linear(2, 1), cfg, float("nan"), stats)


@pytest.mark.fitting
def test_restore_rng_optimizer_and_best_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import random

    from mnp.run_info import seed_process
    from mnp.small import states

    monkeypatch.setattr(states, "make_head", lambda name: torch.nn.Linear(2, 1))
    seed_process(3407)
    cfg = Config("m0", 3407, False, "", "none")
    head = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(head.parameters())
    head(torch.ones(2, 2)).sum().backward()
    optimizer.step()
    path = tmp_path / "best.safetensors"
    save_best(path, head, cfg, 0.51, None)
    rows = [{"improved": True, "threshold": 0.51}]
    states.checkpoint(tmp_path, cfg, head, optimizer, rows, "cpu")
    expected = (torch.rand(4), random.random(), np.random.rand())
    new = torch.nn.Linear(2, 1)
    resumed = torch.optim.AdamW(new.parameters())
    assert states.restore(tmp_path, cfg, new, resumed, "cpu") == rows
    torch.testing.assert_close(new.weight, head.weight, rtol=0, atol=0)
    torch.testing.assert_close(torch.rand(4), expected[0], rtol=0, atol=0)
    assert random.random() == expected[1]
    assert np.random.rand() == expected[2]
    assert int(resumed.state[new.weight]["step"]) == 1
    with pytest.raises(ValueError, match="Resume requires"):
        states.restore(tmp_path, Config("m0", 3417, False, "", "none"), new, resumed, "cpu")
    path.write_bytes(b"different")
    with pytest.raises(ValueError, match="best checkpoint"):
        states.restore(tmp_path, cfg, new, resumed, "cpu")


def test_single_seed_prediction_uses_original_threshold(tmp_path: Path) -> None:
    import soundfile as sf

    from mnp.small.batches import Batches
    from mnp.small.evaluation import predict
    from mnp.small.states import Detector

    class FakeHead(torch.nn.Module):
        def forward(self, values: torch.Tensor, aux: torch.Tensor | None) -> torch.Tensor:
            assert aux is None
            return values[:, 0]

    rows = []
    for i in range(4):
        row = Row(i, f"{i}.wav", "test", i % 2, "codec_unseen_eval" if i < 2 else "vocoder_eval")
        sf.write(tmp_path / row.path, np.full(64000, float(row.label) - 0.5), 16000)
        rows.append(row)
    inputs = SmallInputs(rows, None, "")
    batches = Batches(inputs, tmp_path, "cpu", None, None)
    cfg = Config("m0", 3407, False, "", "none")
    detector = Detector(cfg, FakeHead(), 0.75, None)
    values, rates = predict(batches, {"m0": detector}, torch.nn.Identity(), False)
    assert float(values["m0_threshold"]) == 0.75
    assert rates["m0"]["cu_eer"] == 0.0
    assert rates["m0"]["cu_fake_miss"] == 100.0
    assert rates["m0"]["auc"] == 100.0


@pytest.mark.fitting
def test_require_matching_statistics() -> None:
    from mnp.small.evaluation import validate_inputs
    from mnp.small.states import Detector

    rows = [Row(i, f"{i}.wav", "train", i % 2, "train_dev") for i in range(12)]
    inputs = SmallInputs(rows, np.ones((len(rows), 127), np.float32), "a" * 64)
    cfg = Config("mn-p", 3407, False, "a" * 64, "none")
    detector = Detector(cfg, torch.nn.Identity(), 0.5, select_stats(inputs, False))
    validate_inputs(inputs, detector)
    with pytest.raises(ValueError, match="statistics"):
        validate_inputs(
            SmallInputs(rows, np.zeros((len(rows), 127), np.float32), "a" * 64), detector
        )
