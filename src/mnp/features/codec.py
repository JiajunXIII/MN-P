"""B5 codebook occupancy and reconstruction statistics with local EnCodec weights."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from ..data import sha256
from .acoustics import EPS
from .crossband import _level, _power, _rms

ENCODEC_SHA256 = "d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf"


def codebook_stats(codes: Tensor) -> np.ndarray:
    """Eight values per codebook followed by the overall transition rate."""
    if codes.ndim != 3 or codes.shape[1] != 8 or codes.shape[2] < 2:
        raise ValueError("Expected [batch,8,frames] EnCodec output at 6 kb/s")
    if (codes < 0).any() or (codes >= 1024).any():
        raise ValueError("Invalid EnCodec code index")
    changed = (codes[:, :, 1:] != codes[:, :, :-1]).float()
    transitions = changed.mean(-1).cpu().numpy()
    mean = codes.float().mean(-1).cpu().numpy()
    std = codes.float().std(-1, unbiased=False).cpu().numpy()
    result = np.empty((len(codes), 65), np.float32)
    for i, record in enumerate(codes.cpu().numpy()):
        for j, book in enumerate(record):
            counts = np.bincount(book, minlength=1024)
            highest = np.sort(counts)[::-1]
            total = float(counts.sum()) + EPS
            prob = counts[counts > 0].astype(np.float64) / total
            result[i, 8 * j : 8 * (j + 1)] = [
                len(prob) / 1024,
                -(prob * np.log(prob + EPS)).sum(),
                transitions[i, j],
                1 - transitions[i, j],
                highest[0] / total,
                highest[:5].sum() / total,
                mean[i, j],
                std[i, j],
            ]
    result[:, 64] = changed.mean((1, 2)).cpu().numpy()
    return result


class Codec:
    """Frozen 24 kHz reference model, no implicit network or global cache access."""

    def __init__(self, path: Path, device: str) -> None:
        if sha256(path) != ENCODEC_SHA256:
            raise ValueError("EnCodec SHA-256 mismatch, expected encodec_24khz-d7cc33bc.th")
        from encodec import EncodecModel
        from torchaudio.transforms import Resample

        self.model = EncodecModel.encodec_model_24khz(pretrained=False)
        state = torch.load(path, weights_only=True, map_location="cpu")
        self.model.load_state_dict(state, strict=True)
        self.model.set_target_bandwidth(6.0)
        self.model.eval().requires_grad_(False).to(device)
        self.up = Resample(16000, 24000).to(device)
        self.down = Resample(24000, 16000).to(device)

    @torch.inference_mode()
    def __call__(self, waves: Tensor) -> np.ndarray:
        signal = self.up(waves[:, None])
        encoded = self.model.encode(signal)
        decoded = self.model.decode(encoded)
        codebooks = codebook_stats(torch.cat([codes for codes, _ in encoded], -1))
        length = min(signal.shape[-1], decoded.shape[-1])
        reference = signal[:, :, :length]
        residual = self.down(reference - decoded[:, :, :length]).squeeze(1)
        power = _power(residual)
        # Only B5 includes Nyquist in the highest band.
        low, mid, high = [
            (_level(power, b) + EPS).log() for b in (slice(0, 64), slice(64, 128), slice(128, 257))
        ]
        rms = _rms(residual)
        ratio = rms / _rms(self.down(reference).squeeze(1))
        reconstruction = torch.stack([rms, ratio, low, mid, high, high - low, high - mid], dim=1)
        return np.concatenate((codebooks, reconstruction.cpu().numpy()), axis=1)
