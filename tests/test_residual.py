"""Regression tests for the no-vocals frontend without a corpus or a download."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from mnp.residual import extract_b2, separate
from mnp.separation import _shared_gain_pcm16, prepare_audio


def _waveforms() -> torch.Tensor:
    """Generate a deterministic PCM grid with two nearly silent regions."""
    rng = np.random.default_rng(3407)
    values = rng.integers(-1024, 1024, size=(2, 64_000), dtype=np.int16)
    values[0, :800] = 0
    values[0, 60_000:61_200] = 1
    return torch.from_numpy(values).float() / 32_768


def test_prepare_audio_downmix_repeat_pcm16(tmp_path: Path) -> None:
    path = tmp_path / "short.wav"
    stereo = np.array([[0.25, 0.5], [-0.25, -0.5], [0.00001, 0.00001]], dtype=np.float32)
    sf.write(path, stereo, 16_000, subtype="FLOAT")
    waveforms = prepare_audio(path)
    assert waveforms.shape == (1, 64_000)
    assert waveforms.dtype == torch.float32 and waveforms.device.type == "cpu"
    expected = torch.tensor([[0.375, -0.375, 0.0]]).repeat(1, 21_334)[:, :64_000]
    torch.testing.assert_close(waveforms, expected, rtol=0, atol=0)


def test_prepare_audio_crop_without_gain(tmp_path: Path) -> None:
    path = tmp_path / "long.wav"
    values = _waveforms()
    sf.write(path, values.flatten().numpy(), 16_000, subtype="PCM_16")
    torch.testing.assert_close(prepare_audio(path), values[:1], rtol=0, atol=0)


def test_prepare_audio_resample_before_repeating(tmp_path: Path) -> None:
    pytest.importorskip("torchaudio")
    path = tmp_path / "8khz.wav"
    sf.write(path, _waveforms()[0, :8000].numpy(), 8000, subtype="PCM_16")
    prepared = prepare_audio(path)
    assert prepared.shape == (1, 64_000)
    assert torch.equal(prepared, prepared[:, :16_000].repeat(1, 4))
    assert prepared.abs().max() > 0


@pytest.mark.parametrize("samples", [[], [0.0, np.nan], [np.inf, 0.0], [0.1, -np.inf]])
def test_prepare_audio_rejects_invalid_input(tmp_path: Path, samples: list[float]) -> None:
    path = tmp_path / "invalid.wav"
    sf.write(path, np.asarray(samples, dtype=np.float32), 16_000, subtype="FLOAT")
    with pytest.raises(ValueError, match="empty|finite"):
        prepare_audio(path)


def test_historical_extractor_parity() -> None:
    """Reference coordinates from the original 127-D core, across all blocks."""
    batch = _waveforms()
    before = batch.clone()
    features = extract_b2(batch)
    assert features.shape == (2, 127)
    assert features.dtype == torch.float32
    assert torch.equal(before, batch)
    assert torch.isfinite(features).all()
    torch.testing.assert_close(features[0], extract_b2(batch[:1])[0], atol=1e-4, rtol=1e-4)
    # Pinned values catch band boundaries, pooling order and frequency-major flattening.
    # fmt: off
    positions = [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 16, 23,
        24, 32, 40, 48, 56, 57, 58,
        59, 67, 75, 83, 84, 85,
        86, 88, 93, 94, 96, 101, 102, 104, 109,
        110, 111, 115, 118, 119, 122, 126,
    ]
    expected = torch.tensor([
        -3.329840, 1.789015, -17.727533, -2.556092, -3.195866, -3.055899,
        -2.933520, 0.284968, -3.354468, -3.347560, 0.218502,
        -0.017720, 0.006908, -1.131719, -0.024628, 0.977686, 0.980835, 0.993658,
        0.036516, 0.037082, 0.037270, 0.891241, 0.928136, 0.956456,
        -0.003827, -9.483789, 1.443105, 0.001070, -11.373827, 1.432175,
        0.001826, -8.869394, 1.424511, 0.018953, 0.557287, 0.533726,
        0.042483, -3.048830, -2.846732, 0.040256,
    ])
    # fmt: on
    torch.testing.assert_close(features[0, positions], expected, atol=1e-5, rtol=1e-4)


def test_silent_residual_is_finite() -> None:
    features = extract_b2(torch.zeros(1, 64_000))
    assert torch.isfinite(features).all()
    assert features[0, [56, 57, 58, 83, 84, 85]].eq(0).all()


@pytest.mark.parametrize("shape", [(64_000,), (1, 1, 64_000), (2, 63_999), (0, 64_000)])
def test_reject_incorrect_shape(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="64000"):
        extract_b2(torch.zeros(shape))


def test_reject_nonfinite() -> None:
    waveforms = _waveforms()
    waveforms[0, 1] = torch.nan
    with pytest.raises(ValueError, match="finite"):
        extract_b2(waveforms)


def test_shared_gain_and_pcm_roundtrip() -> None:
    # Only the first example clips, and only on its discarded vocal stem.
    vocals = torch.tensor([[2.0, 0.0], [0.0, 0.1]])
    residual = torch.tensor([[0.5, -0.5], [0.125001, -0.125001]])
    actual = _shared_gain_pcm16(vocals, residual)
    expected = torch.tensor([[8183, -8184], [4096, -4097]]) / 32_768
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_missing_weights_fail_offline() -> None:
    with pytest.raises(FileNotFoundError, match="955717e8"):
        separate(_waveforms(), Path(__file__).parent)


def test_wrong_weights_are_rejected_before_deserialization(tmp_path: Path) -> None:
    (tmp_path / "955717e8-8726e21a.th").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="SHA-256"):
        separate(_waveforms(), tmp_path)


@pytest.mark.skipif(not os.getenv("MNP_DEMUCS_DIR"), reason="Optional local HTDemucs weights")
def test_local_htdemucs() -> None:
    residual = separate(_waveforms()[:1], Path(os.environ["MNP_DEMUCS_DIR"]))
    assert residual.shape == (1, 64_000)
    assert torch.isfinite(residual).all()
    assert residual.abs().max() > 0
    assert torch.equal(residual * 32_768, (residual * 32_768).round())
    assert torch.isfinite(extract_b2(residual)).all()
