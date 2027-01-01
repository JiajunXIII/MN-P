"""Frame sequence and artifact checks for the MN-S structural ablation."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from mnp.ablation import FrameProjector, SequenceHead, extract_frames, load_bundle


def test_frame_layout_and_deltas() -> None:
    wave = torch.randn(2, 64000, generator=torch.Generator().manual_seed(3407))
    frames = extract_frames(wave)
    assert frames.shape == (2, 397, 44)
    assert torch.isfinite(frames).all()
    torch.testing.assert_close(frames[:, :, 3], frames[:, :, 2] - frames[:, :, 0])
    torch.testing.assert_close(frames[:, :, 4], frames[:, :, 2] - frames[:, :, 1])
    torch.testing.assert_close(frames[:, :, 6], frames[:, :, 1] - frames[:, :, 0])
    assert frames[:, 0, 7:10].count_nonzero().item() == 0
    torch.testing.assert_close(frames[:, 1:, 7:10], torch.diff(frames[:, :, :3], dim=1))
    assert FrameProjector()(frames).shape == (2, 199, 1024)


def test_silent_residual_is_finite() -> None:
    flat = extract_frames(torch.zeros(1, 64000))
    assert torch.isfinite(flat).all()
    assert torch.equal(flat[:, 0], flat[:, -1])


@pytest.mark.parametrize("bad", [torch.empty(1, 127), torch.full((1, 64000), float("nan"))])
def test_reject_invalid_residual(bad: torch.Tensor) -> None:
    with pytest.raises(ValueError):
        extract_frames(bad)


def test_no_pooled_input() -> None:
    with pytest.raises(ValueError, match="397"):
        FrameProjector()(torch.zeros(1, 127))


def test_sequence_forward() -> None:
    model = SequenceHead().eval()
    with torch.inference_mode():
        out = model(torch.zeros(1, 10, 199, 1024), torch.zeros(1, 64000))
    assert out.shape == (1,)
    assert torch.isfinite(out).all()


def test_reject_tampering_before_loading_weights(tmp_path: Path) -> None:
    (tmp_path / "test-3407.csv").write_text("changed", encoding="utf8")
    with pytest.raises(ValueError, match="SHA-256"):
        load_bundle(tmp_path, 3407)
