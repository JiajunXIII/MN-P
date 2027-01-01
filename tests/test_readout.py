"""Paper-specific sampler, transforms, label order and readout checks."""

import numpy as np
import pytest
import torch

from mnp.readout import LinearConfig, balanced_batches, fit_transform, loss_for, train_linear


def test_sampler_reproduces_legacy_epoch_rng() -> None:
    groups = np.array([2, 1, 1, 0, 0, 0, 0, 2, 0, 2, 2, 0, 0])
    rng = np.random.default_rng(3407)
    original = [np.flatnonzero(groups == i) for i in range(3)]
    pools = [list(rng.permutation(x)) for x in original]
    expected = []
    for _ in range(2):
        batch = []
        for k, n in enumerate((3, 3, 2)):
            for _ in range(n):
                if not pools[k]:
                    pools[k] = list(rng.permutation(original[k]))
                batch.append(int(pools[k].pop(0)))
        rng.shuffle(batch)
        expected.append(batch)
    result = list(balanced_batches(groups, 8, 3407))
    assert np.array_equal(result, expected)
    assert not np.array_equal(result, list(balanced_batches(groups, 8, 3408)))


@pytest.mark.fitting
def test_fit_medians_only_on_train() -> None:
    matrix = np.array([[1, 5, np.nan], [3, 5, 7], [np.nan, 5, 8], [100, 12, 12]], dtype=np.float32)
    stats, values = fit_transform(matrix, np.array([0, 1, 2]))
    assert stats[0].tolist() == [2, 5, 7.5]
    assert values[2, 0] == 0 and values[0, 2] == 0 and values[3, 1] == 7
    assert np.isnan(matrix[2, 0])
    matrix[2, 0] = np.inf
    with pytest.raises(ValueError):
        fit_transform(matrix, np.array([0, 1, 2]))


def test_losses_use_unbalanced_counts() -> None:
    y = np.array([0, 1, 1, 1])
    assert float(loss_for(y, 1, "cpu").pos_weight) == pytest.approx(1 / 3)
    torch.testing.assert_close(loss_for(y, 2, "cpu").weight, torch.tensor([2.0, 2 / 3]))


@pytest.mark.fitting
def test_fitting_repeats() -> None:
    cfg = LinearConfig(epochs=3, batch_size=8)
    x = np.random.default_rng(2).normal(size=(24, 6)).astype(np.float32)
    y = np.arange(len(x)) % 2
    args = (x, y, np.arange(16), np.arange(16, 24), y[:16], 1, cfg, "cpu")
    first = train_linear(*args)
    second = train_linear(*args)
    torch.testing.assert_close(first.weight, second.weight, rtol=0, atol=0)
    assert first.best_epoch == 1 + np.argmin([r["dev_loss"] for r in first.history])
