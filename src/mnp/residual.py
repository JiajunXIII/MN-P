"""Pooled no-vocals representation used by MN-P (127 raw features)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from .separation import separate, validate_waveforms

__all__ = ["extract_b2", "separate"]

_EPS = 1e-8
# STFT frequency bins for the half-open bands [0, 2), [2, 4), [4, 8) kHz.
_BANDS = (slice(0, 64), slice(64, 128), slice(128, 256))


def _stats(values: Tensor) -> Tensor:
    """Summarize each finite trajectory, using population standard deviation."""
    # Explicit sums/divisors preserve the historical float32 reductions.
    count = values.new_full((values.shape[0],), values.shape[1])
    mean = values.sum(dim=1) / count
    std = ((values - mean[:, None]).square().sum(dim=1) / count).sqrt()
    quantiles = torch.quantile(values, values.new_tensor([0.25, 0.5, 0.75]), dim=1)
    return torch.stack(
        [
            mean,
            std,
            values.amin(dim=1),
            values.amax(dim=1),
            *quantiles.unbind(0),
            values.diff(dim=1).abs().sum(dim=1) / (count - 1),
        ],
        dim=1,
    )


def _correlation(x: Tensor, y: Tensor) -> Tensor:
    """Return zero for a flat trajectory as in the original extractor."""
    count = x.new_full((x.shape[0], 1), x.shape[1])
    x = x - x.sum(dim=1, keepdim=True) / count
    y = y - y.sum(dim=1, keepdim=True) / count
    var_x, var_y = x.square().sum(dim=1), y.square().sum(dim=1)
    corr = (x * y).sum(dim=1) / torch.sqrt(var_x * var_y + _EPS)
    return torch.where((var_x < _EPS) | (var_y < _EPS), 0.0, corr)


def _band_correlations(low: Tensor, mid: Tensor, high: Tensor) -> Tensor:
    return torch.stack(
        [_correlation(low, mid), _correlation(low, high), _correlation(mid, high)],
        dim=1,
    )


def _spectral_shape(power: Tensor) -> Tensor:
    """One slope, eight temporal flatness stats and eight spectral profile stats."""
    log_mean = (power.mean(dim=2) + _EPS).log()
    freq = torch.arange(power.shape[1], device=power.device, dtype=power.dtype)
    freq = freq / (power.shape[1] - 1)
    freq = freq - freq.mean()
    slope = ((log_mean - log_mean.mean(dim=1, keepdim=True)) * freq).sum(dim=1)
    slope = slope / (freq.square().sum() + _EPS)
    flatness = (power + _EPS).log().mean(dim=1).exp() / (power.mean(dim=1) + _EPS)
    return torch.cat([slope[:, None], _stats(flatness), _stats(log_mean)], dim=1)


def _pool(power: Tensor) -> Tensor:
    """Preserve the training matrix's block order (24 + 35 + 27 + 24 + 17)."""
    envelopes = [(power[:, band].contiguous().mean(dim=1) + _EPS).log() for band in _BANDS]
    low, mid, high = envelopes
    total = torch.logaddexp(torch.logaddexp(low, mid), high)
    relations = (high - low, high - mid, high - total, mid - low)
    deltas = [band.diff(dim=1) for band in envelopes]
    log_power = power.log()
    padded = F.pad(log_power[:, None], (2, 2, 2, 2), mode="reflect")
    residual = log_power - F.avg_pool2d(padded, kernel_size=5, stride=1).squeeze(1)
    return torch.cat(
        [
            *(_stats(band) for band in envelopes),
            *(_stats(relation) for relation in relations),
            _band_correlations(*envelopes),
            *(_stats(delta) for delta in deltas),
            _band_correlations(*deltas),
            *(_stats(residual[:, band].flatten(start_dim=1)) for band in _BANDS),
            _spectral_shape(power),
        ],
        dim=1,
    )


@torch.no_grad()
def extract_b2(waveforms: Tensor) -> Tensor:
    """Map [batch, 64000] no-vocals PCM samples at 16 kHz to unscaled [batch, 127].

    Values must be floating-point amplitudes. Use the checkpoint's training
    statistics to standardize these features before feeding them to the detector.
    """
    validate_waveforms(waveforms)
    stft = torch.stft(
        waveforms.float(),
        n_fft=512,
        hop_length=160,
        win_length=400,
        window=torch.hann_window(400, dtype=torch.float32, device=waveforms.device),
        center=False,
        return_complex=True,
    )
    features = _pool(stft.abs().square() + _EPS)
    if not torch.isfinite(features).all():
        raise ValueError("Non-finite residual features, check the waveform amplitudes")
    return features
