"""Guard the four protocol-matched external baselines in Table 2."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from mnp.baselines.checkpoint import (
    Detector,
    load_detector,
    restore_progress,
    save_detector,
    validate_history,
)
from mnp.baselines.evaluation import load_models, score_predictions
from mnp.baselines.models import SYSTEMS, Baseline, FADRouter, fake_scores, feature_views
from mnp.baselines.optimization import balanced_batches, sam_perturbation, weighted_ce
from mnp.baselines.training import Config, Job, epoch_batches, training_rows
from mnp.data import PAPER_FILES, Row


def test_feature_views_follow_actual_experiments() -> None:
    states = tuple(torch.full((2, 3, 5), float(i)) for i in range(25))
    views = feature_views(states, SYSTEMS)
    assert list(views["fad"][0, :, 0, 0]) == list(range(24))
    assert list(views["xls-r-sls"][0, :, 0, 0]) == list(range(1, 25))
    for name in ("w2v2-aasist-csam", "w2v2-nes2net"):
        assert torch.equal(views[name], states[5])


@pytest.mark.fitting
def test_fad_only_selected_experts_receive_gradients() -> None:
    router = FADRouter(channels=4, layers=2, per_layer=2, width=3)
    router.eval()
    with torch.no_grad():
        router.gate.weight.zero_()
        router.gate.bias.copy_(torch.tensor([0.0, 3.0, 2.0, -1.0]))
    x = torch.ones(1, 2, 3, 4)
    x[:, 1] *= 2
    result = router(x, torch.ones(1, 3, 4))
    w = torch.softmax(torch.tensor([3.0, 2.0]), 0)
    expected = router.experts[1](x[:, 0]) * w[0] + router.experts[2](x[:, 1]) * w[1]
    torch.testing.assert_close(result, expected)
    result.sum().backward()
    assert [e.net[0].weight.grad is not None for e in router.experts] == [False, True, True, False]


def test_domain_sampler_reproduces_shuffle_and_cycles() -> None:
    rows = [
        Row(
            i,
            "codecfake/train/a.wav" if i < 5 else "asvspoof2019_la/train/a.wav",
            "train",
            int(i % 2),
            "train_dev",
        )
        for i in range(10)
    ]
    batches = list(balanced_batches(rows, 3407, 1))
    assert len(batches) == 2 and batches == list(balanced_batches(rows, 3407, 1))
    assert batches != list(balanced_batches(rows, 3407, 2))
    assert all(len(batch) == 8 and sum(i < 5 for i in batch) == 4 for batch in batches)
    assert set(batches[0] + batches[1]) == set(range(10))
    with pytest.raises(ValueError):
        list(balanced_batches(rows[:5], 3407, 1))


def test_loss_normalizes_by_batch_size_and_scores_use_positive_class() -> None:
    logits = torch.zeros(2, 2)
    labels = torch.tensor([0, 1])
    assert weighted_ce(logits, labels).item() == pytest.approx(math.log(2) * (1 + 5160 / 45598) / 2)
    assert fake_scores(torch.tensor([[0.0, 4.0]])).item() == pytest.approx(
        torch.sigmoid(torch.tensor(4.0)).item()
    )
    with pytest.raises(ValueError):
        fake_scores(torch.ones(2, 1))


@pytest.mark.fitting
def test_sam_restores_weights_and_batch_norm_on_failure() -> None:
    model = nn.Sequential(nn.Linear(3, 2), nn.BatchNorm1d(2))
    model[0].weight.grad = torch.ones_like(model[0].weight)
    initial = model[0].weight.detach().clone()
    with pytest.raises(RuntimeError, match="interrupt"), sam_perturbation(model, 0.05):
        assert (model[0].weight - initial).norm().item() == pytest.approx(0.05, rel=2e-6)
        assert model[1].momentum == 0
        raise RuntimeError("interrupt")
    assert torch.equal(model[0].weight, initial)
    assert model[1].momentum == pytest.approx(0.1)


@pytest.mark.parametrize(
    "name,count",
    [
        ("fad", 25822058),
        ("w2v2-aasist-csam", 447242),
        ("xls-r-sls", 23050245),
        ("w2v2-nes2net", 511794),
    ],
)
def test_head_geometry(name: str, count: int) -> None:
    model = Baseline(name).eval()
    assert sum(p.numel() for p in model.parameters()) == count
    with torch.inference_mode():
        last = torch.zeros(1, 199, 1024)
        views = feature_views((last,) * 25, (name,))
        result = model(views[name], last)
        assert result.shape == (1, 2)
        assert torch.isfinite(result).all()
        if name == "xls-r-sls":
            assert fake_scores(result)[0] == 0.5


def test_head_round_trip_and_smoke_isolation(tmp_path: Path) -> None:
    model = Baseline("w2v2-nes2net")
    target = tmp_path / "best.safetensors"
    save_detector(target, model, 3407, 0.62, smoke=True)
    with pytest.raises(ValueError, match="smoke"):
        load_detector(target)
    restored = load_detector(target, smoke=True)
    assert restored.threshold == 0.62 and restored.seed == 3407
    assert all(
        torch.equal(v, restored.model.state_dict()[k]) for k, v in model.state_dict().items()
    )
    with pytest.raises(ValueError):
        save_detector(target, model, 3407, float("nan"), smoke=False)
    with pytest.raises(ValueError, match="Duplicate"):
        load_models([target, target], "cpu", True)


class _Rows:
    def __init__(self, interrupt: bool) -> None:
        self.interrupt = interrupt
        self.calls = 0
        self.rows = [
            Row(
                i,
                ("codecfake" if i < 8 else "asvspoof2019_la") + f"/train/{i}.wav",
                "train",
                i % 2,
                "train_dev",
            )
            for i in range(16)
        ]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        self.calls += 1
        if self.interrupt and self.calls > 8:
            raise RuntimeError("interruption")
        return torch.tensor([idx / 16.0, 1.0]), self.rows[idx].label


class _Encoder(nn.Module):
    def forward(self, wave: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return (wave,) * 25


class _TinyHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(2, 4), nn.Dropout(0.2), nn.Linear(4, 2))

    def forward(self, view: torch.Tensor, _: torch.Tensor) -> torch.Tensor:
        return self.layers(view)


def _job(cfg: Config, folder: Path) -> Job:
    model = _TinyHead()
    return Job(cfg, _Encoder(), model, torch.optim.AdamW(model.parameters()), folder, True)


@pytest.mark.parametrize("system", ["w2v2-aasist-csam", "w2v2-nes2net"])
@pytest.mark.fitting
def test_partial_epoch_resumes_with_adam_and_dropout(tmp_path: Path, system: str) -> None:
    cfg = Config(system, 3407, "cpu", 0, True, checkpoint_interval=1)
    first = tmp_path / "first"
    first.mkdir()
    torch.manual_seed(3407)
    whole = _job(cfg, first)
    expected = whole.train_epoch(_Rows(False), [], 0, 0.0, 0)
    torch.manual_seed(3407)
    interrupted = _job(cfg, tmp_path)
    with pytest.raises(RuntimeError, match="interruption"):
        interrupted.train_epoch(_Rows(True), [], 0, 0.0, 0)
    resumed = _job(cfg, tmp_path)
    with pytest.raises(ValueError, match="Incompatible"):
        restore_progress(
            tmp_path, {**cfg.metadata(), "seed": 3417}, resumed.model, resumed.optimizer
        )
    cursor = restore_progress(tmp_path, cfg.metadata(), resumed.model, resumed.optimizer)
    assert cursor[1] == 1 and cursor[3] == 8
    assert resumed.train_epoch(_Rows(False), *cursor) == expected
    for left, right in zip(whole.model.parameters(), resumed.model.parameters(), strict=True):
        assert torch.equal(left, right)


def test_main_shuffling_keeps_short_batch_and_excludes_test() -> None:
    cfg = Config("fad", 3407, "cpu", 0, False)
    rows = _Rows(False).rows[:10]
    batches = epoch_batches(rows, cfg, 1)
    assert [len(b) for b in batches] == [8, 2]
    assert sorted(batches[0] + batches[1]) == list(range(10))
    with pytest.raises(ValueError, match="train and dev"):
        training_rows(rows, "test", False)


def test_seed_specific_thresholds_and_missing_runs() -> None:
    model = SimpleNamespace(system="w2v2-nes2net")
    rows = [Row(i, f"{i}.wav", "test", i % 2, "codec_unseen_eval") for i in range(4)]
    detectors = {
        str(seed): Detector(model, seed, t, False)
        for seed, t in [(3407, 0.3), (3411, 0.55), (3417, 0.9)]
    }
    scores = {name: np.array([0.0, 0.5, 0.1, 0.6]) for name in detectors}
    result = score_predictions(rows, detectors, scores, False)
    assert result["table"] == 2 and result["unit"] == "percent"
    assert result["manifest_sha256"] == PAPER_FILES["manifest.csv"]
    assert (result["rows"], result["cu_rows"]) == (4, 4)
    assert (result["fake_rows"], result["cu_fake_rows"]) == (2, 2)
    assert result["three_seed_mean_percent"][model.system]["fake_miss"] == 50
    assert result["per_seed_percent"][model.system][3417]["cu_fake_miss"] == 100
    assert score_predictions(rows, detectors, scores, True)["per_seed_percent"] == {}
    partial = {key: detectors[key] for key in ("3407", "3417")}
    selected = {k: scores[k] for k in partial}
    assert score_predictions(rows, partial, selected, False)["three_seed_mean_percent"] == {}


def test_baseline_report_rejects_inconsistent_inputs() -> None:
    rows = [Row(i, f"{i}.wav", "test", i % 2, "codec_unseen_eval") for i in range(4)]
    head = Detector(SimpleNamespace(system="fad"), 3407, 0.5, False)
    heads = {"fad-3407": head}
    scores = {"fad-3407": np.array([0.0, 0.5, 0.1, 0.6])}
    with pytest.raises(ValueError, match="score keys"):
        score_predictions(rows, heads, {}, False)
    with pytest.raises(ValueError, match="test rows"):
        score_predictions(rows[:3] + rows[:1], heads, scores, False)
    with pytest.raises(ValueError, match="test rows"):
        score_predictions([Row(0, "0.wav", "dev", 1, "train_dev"), *rows[1:]], heads, scores, False)
    with pytest.raises(ValueError, match="invalid score"):
        score_predictions(rows, heads, {"fad-3407": np.array([0, 1, 2, 3])}, False)
    with pytest.raises(ValueError, match="diagnostic"):
        score_predictions(rows, {"fad-3407": Detector(head.model, 3407, 0.5, True)}, scores, False)


@pytest.mark.parametrize("wrong", ["unknown", "m0-aasist", "mn-s"])
def test_invalid_baseline_system(wrong: str) -> None:
    with pytest.raises(ValueError, match="system"):
        Config(wrong, 3407, "cpu", 0, False)


def test_baseline_validation_history_rejects_inconsistent_metadata() -> None:
    settings = Config("fad", 3407, "cpu", 0, False).metadata()
    first = {"epoch": 1, "improved": True, "stale": 0, "dev_loss": 0.12, "threshold": 0.62}
    second = {"epoch": 2, "improved": False, "stale": 1, "dev_loss": 0.14, "threshold": 0.53}
    assert validate_history([], settings) is None
    assert validate_history([first, second], settings) == first
    for change in (
        {"epoch": 4},
        {"threshold": float("inf")},
        {"dev_loss": float("nan")},
        {"improved": True},
        {"stale": 0},
    ):
        with pytest.raises(ValueError, match="history"):
            validate_history([first, {**second, **change}], settings)
