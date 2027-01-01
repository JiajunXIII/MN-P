"""B4 WORLD statistics shared across the original and separated waveform views."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .acoustics import BANDS, EPS, stats


def _corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or x.std() < EPS or y.std() < EPS:
        return 0.0
    value = float(np.corrcoef(x, y)[0, 1])
    return value if np.isfinite(value) else 0.0


@dataclass(frozen=True)
class World:
    """One WORLD decomposition, reused for pooled and cross-view descriptors."""

    pitch: np.ndarray
    voiced: np.ndarray
    log_spectrum: np.ndarray
    logit_ap: np.ndarray
    bands: tuple[tuple[np.ndarray, np.ndarray], ...]

    @classmethod
    def analyze(cls, wave: np.ndarray) -> World:
        import pyworld as pw

        x = np.ascontiguousarray(wave, dtype=np.float64)
        initial, times = pw.dio(x, 16000, frame_period=10.0)
        f0 = pw.stonemask(x, initial, times, 16000)
        spectral = pw.cheaptrick(x, f0, times, 16000) + EPS
        ap = np.clip(pw.d4c(x, f0, times, 16000), 1e-5, 1 - 1e-5)
        logit = np.log(ap / (1 - ap))
        freqs = np.linspace(0, 8000, spectral.shape[1])
        bands = []
        for low, high in BANDS:
            mask = (freqs >= low) & (freqs < high)
            bands.append((np.log(spectral[:, mask].mean(1) + EPS), logit[:, mask].mean(1)))
        return cls(f0, f0 > 0, np.log(spectral), logit, tuple(bands))

    def pooled(self) -> np.ndarray:
        """Return 189 coordinates including voiced/unvoiced AP contrast."""
        v = self.voiced
        f0 = self.pitch[v]
        log_f0 = np.log(f0 + EPS)
        values = [
            v.mean(),
            *stats(f0),
            *stats(np.diff(log_f0) if len(f0) > 2 else np.empty(0)),
            *stats(self.log_spectrum),
            *stats(self.logit_ap),
        ]
        for spectral, ap in self.bands:
            for region in (slice(None), v, ~v):
                values.extend(stats(spectral[region]))
                values.extend(stats(ap[region]))
            values.append((ap[v].mean() if v.any() else 0) - (ap[~v].mean() if (~v).any() else 0))
        for band in self.bands:
            values.extend(_corr(log_f0, level[v]) if len(f0) > 2 else 0.0 for level in band)
        values.extend(_corr(sp, ap) for sp, ap in self.bands)
        return np.asarray(values, np.float32)

    def _pitch_corr(self, other: World) -> float:
        mask = self.voiced & other.voiced
        if mask.sum() <= 2:
            return 0.0
        return _corr(np.log(self.pitch[mask] + EPS), np.log(other.pitch[mask] + EPS))

    def relation(self, vocals: World, residual: World, error: np.ndarray) -> np.ndarray:
        """B4-XV uses all three views and the waveform reconstruction error."""
        x, v, n = self.voiced.mean(), vocals.voiced.mean(), residual.voiced.mean()
        values = [
            v - x,
            n - x,
            n / max(abs(v), EPS),
            self._pitch_corr(vocals),
            self._pitch_corr(residual),
            vocals._pitch_corr(residual),
        ]
        for mix, voice, noise in zip(self.bands, vocals.bands, residual.bands, strict=True):
            for a, b, c in zip(mix, voice, noise, strict=True):
                values.extend([b.mean() - a.mean(), c.mean() - a.mean(), c.mean() - b.mean()])
            values.extend([_corr(voice[0], noise[0]), _corr(voice[1], noise[1])])
        return np.asarray([*values, *stats(error)], np.float32)
