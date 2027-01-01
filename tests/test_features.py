"""Numeric checks against the paper extractors on deterministic waveforms."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from mnp.features.acoustics import Lfcc, phase_features
from mnp.features.codec import Codec, codebook_stats
from mnp.features.crossband import crossband, relation
from mnp.features.hierarchy import Hierarchy, bank_features
from mnp.features.world import World
from mnp.residual import extract_b2


def clips() -> torch.Tensor:
    rng = np.random.default_rng(3407)
    samples = rng.integers(-1024, 1024, size=(2, 64_000), dtype=np.int16)
    samples[0, :800] = 0
    samples[0, 60_000:61_200] = 1
    return torch.from_numpy(samples).float() / 32_768


def test_lfcc_coordinates() -> None:
    pytest.importorskip("torchaudio")
    values = Lfcc("cpu")(clips())
    assert values.shape == (2, 120)
    np.testing.assert_allclose(
        values[0, [0, 1, 12, 19, 60, 78, 81, 119]],
        [
            -3.83034968,
            -0.02061826,
            -0.00432383,
            0.01418514,
            8.98557186,
            0.25252521,
            0.13786814,
            0.03678042,
        ],
        atol=2e-5,
        rtol=2e-5,
    )


def test_crossband_both_blocks() -> None:
    x = clips()
    cb = crossband(x)
    assert cb.shape == (2, 324)
    torch.testing.assert_close(cb[:, :127], extract_b2(x))
    np.testing.assert_allclose(
        cb[0, [127, 140, 153, 158, 177, 201, 259, 270, 285, 299, 313, 323]],
        [
            -3.00492072,
            -3.25787663,
            6.56703472,
            -2.97721124,
            4.95110321,
            0.236742407,
            1.21571398,
            -1.76058149,
            5.53234291,
            -2.96272635,
            0.556019008,
            0.1880427,
        ],
        atol=2e-5,
        rtol=2e-5,
    )
    silent = crossband(torch.zeros_like(x))
    assert torch.isfinite(silent[:, :127]).all()
    assert torch.isnan(silent[:, 127:]).all()


def test_relation_coordinates() -> None:
    x = clips()
    v = x * 0.7
    n = x.roll(5, dims=1) * 0.125
    values = relation(x, v, n)
    assert values.shape == (2, 27)
    np.testing.assert_allclose(
        values[0, [0, 1, 4, 7, 10, 11, 14, 16, 19, 22, 26]],
        [
            0.17874658,
            0.12512466,
            0.01562296,
            -3.44533944,
            0.00283469,
            0.9731406,
            0.99697137,
            0.4234131,
            0.4873847,
            1.00000012,
            0.04543576,
        ],
        atol=2e-5,
        rtol=2e-5,
    )


def test_phase_coordinates() -> None:
    pytest.importorskip("scipy")
    values = phase_features(clips()[0].numpy())
    assert values.shape == (200,)
    np.testing.assert_allclose(
        values[[0, 1, 12, 23, 60, 78, 81, 102, 132, 199]],
        [
            0.00540629,
            1.79964304,
            -2.56768489,
            1.87867332,
            -63.3614655,
            0.71359336,
            1.79533911,
            0.70247006,
            -64.9064026,
            1.87649429,
        ],
        atol=2e-5,
        rtol=2e-5,
    )


def test_world_views() -> None:
    pytest.importorskip("pyworld")
    x = clips()[0].numpy()
    v, n = x * 0.7, np.roll(x, 5) * 0.125
    original, vocals, residual = map(World.analyze, (x, v, n))
    original_features = original.pooled()
    contrast = original.relation(vocals, residual, x - (v + n))
    assert original_features.shape == (189,)
    assert contrast.shape == (38,)
    np.testing.assert_allclose(
        original_features[[0, 1, 15, 20, 45, 50, 80, 102, 125, 181, 188]],
        [
            0.03241895,
            103.491531,
            0.17814145,
            -5.22319794,
            11.5129156,
            0.188443795,
            0,
            -8.07638741,
            11.5129156,
            0,
            0,
        ],
        atol=3e-4,
        rtol=3e-4,
    )
    np.testing.assert_allclose(
        contrast[[1, 6, 20, 37]],
        [-0.01246883, -0.69193798, 0.97290653, 0.00655752],
        atol=3e-4,
        rtol=3e-4,
    )


def test_codebook_repetition_and_transitions() -> None:
    values = codebook_stats(torch.tensor([[[0, 0, 1, 0]] * 8]))
    assert values.shape == (1, 65)
    np.testing.assert_allclose(
        values[0, [0, 2, 3, 4, 5, 6, 64]],
        [2 / 1024, 2 / 3, 1 / 3, 0.75, 1, 0.25, 2 / 3],
        rtol=1e-5,
        atol=1e-7,
    )
    with pytest.raises(ValueError):
        codebook_stats(torch.ones((1, 7, 300), dtype=torch.long))


def test_bank_feature_order() -> None:
    layers = tuple(torch.full((2, 8, 4), float(i)) for i in range(25))
    values = bank_features(layers)
    assert values.shape == (2, 12 * 4 + 75)
    np.testing.assert_allclose(
        values[0, [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44]],
        [5.5, 0, 9.5, 0, 22.5, 0, 4, 0, 17, 0, 13, 0],
    )


def test_codec_rejects_corrupt_model(tmp_path: Path) -> None:
    path = tmp_path / "encodec.th"
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="SHA-256"):
        Codec(path, "cpu")


@pytest.mark.skipif(not os.getenv("MNP_ENCODEC"), reason="Optional EnCodec weights")
def test_reference_codec() -> None:
    values = Codec(Path(os.environ["MNP_ENCODEC"]), "cpu")(clips())
    assert values.shape == (2, 72)
    assert np.isfinite(values).all()
    assert ((values[:, 0] > 0) & (values[:, 0] <= 1)).all()


@pytest.mark.skipif(not os.getenv("MNP_XLSR"), reason="Optional XLS-R weights")
def test_three_banks() -> None:
    values = Hierarchy(Path(os.environ["MNP_XLSR"]), "cpu")(clips())
    assert values.shape == (2, 12363)
    assert np.isfinite(values).all()
