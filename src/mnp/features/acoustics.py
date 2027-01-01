"""B1 LFCC and B3 phase/group-delay features for fixed four-second clips."""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

BANDS = ((0, 2000), (2000, 4000), (4000, 8000))
EPS = 1e-8


def stats(values: np.ndarray) -> np.ndarray:
    """Eight float32 descriptors in the original row-major flattening order."""
    x = np.asarray(values, dtype=np.float32)
    x = x[np.isfinite(x)]
    if not x.size:
        return np.zeros(8, np.float32)
    return np.asarray(
        [
            x.mean(),
            x.std(),
            x.min(),
            x.max(),
            *np.percentile(x, (25, 50, 75)),
            np.abs(np.diff(x)).mean() if len(x) > 1 else 0,
        ],
        np.float32,
    )


class Lfcc:
    """B1 uses centered Hamming frames with natural logarithms, no CMVN."""

    def __init__(self, device: str) -> None:
        from torchaudio.transforms import LFCC, ComputeDeltas

        self.lfcc = LFCC(
            sample_rate=16000,
            n_filter=20,
            n_lfcc=20,
            log_lf=True,
            speckwargs={
                "n_fft": 512,
                "win_length": 400,
                "hop_length": 160,
                "window_fn": torch.hamming_window,
                "center": True,
                "power": 2.0,
            },
        ).to(device)
        self.delta = ComputeDeltas().to(device)

    @torch.inference_mode()
    def __call__(self, waves: Tensor) -> np.ndarray:
        static = self.lfcc(waves)
        delta = self.delta(static)
        frames = torch.cat((static, delta, self.delta(delta)), dim=1).transpose(1, 2).cpu().numpy()
        return np.concatenate((frames.mean(1), frames.std(1)), axis=1)


def phase_features(wave: np.ndarray) -> np.ndarray:
    """B3 includes unwrapped phase differences and circular residuals."""
    from scipy.ndimage import uniform_filter
    from scipy.signal import stft

    freqs, _, spectrum = stft(
        np.asarray(wave, dtype=np.float64),
        fs=16000,
        window="hann",
        nperseg=400,
        noverlap=240,
        nfft=512,
        boundary=None,
        padded=False,
    )
    magnitude = np.abs(spectrum) + EPS
    phase = np.angle(spectrum)
    time = np.unwrap(phase, axis=1)
    dt = np.diff(time, axis=1)
    df = np.diff(np.unwrap(phase, axis=0), axis=0)
    residual = time - uniform_filter(time, size=(5, 5), mode="reflect")
    circular = [residual, np.sin(residual), np.cos(residual)]
    parts = [dt, df, -df, *circular]
    strong = magnitude > np.quantile(magnitude, 0.70)
    parts.append(dt[strong[:, :-1]])
    parts.extend(values[strong] for values in circular)
    for low, high in BANDS:
        band = (freqs >= low) & (freqs < high)
        parts.extend(values[band] for values in [dt, *circular])
        parts.append(-df[band[:-1]])
    return np.concatenate([stats(values) for values in parts])
