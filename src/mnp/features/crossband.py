"""Table 1 original-speech B2-CB and the three-waveform B2-XV comparison."""

from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.nn import functional as F

from ..residual import _BANDS, _correlation, _pool, _stats
from .acoustics import EPS


def _power(waves: Tensor) -> Tensor:
    spectrum = torch.stft(
        waves,
        n_fft=512,
        hop_length=160,
        win_length=400,
        window=torch.hann_window(400, device=waves.device),
        center=False,
        return_complex=True,
    )
    return spectrum.abs().square() + EPS


def _envelopes(power: Tensor) -> list[Tensor]:
    return [(power[:, band].contiguous().mean(1) + EPS).log() for band in _BANDS]


def _masked_stats(values: Tensor, mask: Tensor) -> Tensor:
    """Exclude masked bins from quantiles, and use only adjacent valid pairs."""
    x = values.masked_fill(~mask, float("nan")).flatten(1)
    valid = x.isfinite()
    count = valid.sum(1).clamp(min=1).to(x.dtype)
    mean = x.masked_fill(~valid, 0).sum(1) / count
    delta = (x - mean[:, None]).masked_fill(~valid, 0)
    std = (delta.square().sum(1) / count).sqrt()
    low = x.masked_fill(~valid, float("inf")).amin(1)
    high = x.masked_fill(~valid, float("-inf")).amax(1)
    q = [torch.nanquantile(x, p, dim=1) for p in (0.25, 0.5, 0.75)]
    pairs = valid[:, 1:] & valid[:, :-1]
    mad = x.diff(dim=1).abs().masked_fill(~pairs, 0).sum(1) / pairs.sum(1).clamp(min=1)
    return torch.stack([mean, std, low, high, *q, mad], 1).nan_to_num(nan=0, posinf=0, neginf=0)


def _masked_shape(power: Tensor, mask: Tensor) -> Tensor:
    masked = power.masked_fill(~mask[:, None, :], float("nan"))
    mean_power = (torch.nanmean(masked, dim=2) + EPS).log()
    flatness = torch.nanmean((masked + EPS).log(), dim=1).exp() / (
        torch.nanmean(masked + EPS, dim=1) + EPS
    )
    freqs = torch.arange(power.shape[1], device=power.device, dtype=power.dtype) / (
        power.shape[1] - 1
    )
    freqs = freqs - freqs.mean()
    filled = mean_power.nan_to_num()
    slope = ((filled - filled.mean(1, keepdim=True)) * freqs).sum(1) / (freqs.square().sum() + EPS)
    return torch.cat(
        [
            slope[:, None],
            _masked_stats(flatness, mask),
            _masked_stats(mean_power, mean_power.isfinite()),
        ],
        dim=1,
    )


def _masks(energy: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    frames = max(3, math.ceil(0.02 * energy.shape[1]))
    q60, q40, q30 = torch.quantile(
        energy, energy.new_tensor([0.60, 0.40, 0.30]), dim=1, keepdim=True
    )
    voice = energy >= q60
    speech = voice & (energy >= q40)
    guard = F.max_pool1d(speech.float()[:, None], 5, stride=1, padding=2).squeeze(1) > 0.5
    background = (~voice) & (energy <= q30) & ~guard
    ratio = voice.float().mean(1)
    valid = (
        (ratio > 0.02) & (ratio < 0.98) & (speech.sum(1) >= frames) & (background.sum(1) >= frames)
    )
    return speech, background, valid


@torch.inference_mode()
def crossband(waves: Tensor) -> Tensor:
    """B2-CB concatenates the 127-D core with 197-D energy-region contrasts."""
    power = _power(waves)
    speech, background, valid = _masks(power.sum(1))
    low, mid, high = _envelopes(power)
    total = torch.logaddexp(torch.logaddexp(low, mid), high)
    parts = []
    for trajectory in (low, mid, high):
        s = _masked_stats(trajectory, speech)
        n = _masked_stats(trajectory, background)
        parts.extend([s, n, s[:, :1] - n[:, :1]])
    for difference in (high - low, high - mid, high - total, mid - low):
        parts.extend(_masked_stats(difference, mask) for mask in (speech, background))
    log_power = power.log()
    padded = F.pad(log_power[:, None], (2, 2, 2, 2), mode="reflect")
    local = log_power - F.avg_pool2d(padded, kernel_size=5, stride=1).squeeze(1)
    for band in _BANDS:
        parts.extend(
            _masked_stats(local[:, band].contiguous(), mask[:, None])
            for mask in (speech, background)
        )
    parts.extend(_masked_shape(power, mask) for mask in (speech, background))
    region = torch.cat(parts, dim=1).masked_fill(~valid[:, None], float("nan"))
    return torch.cat([_pool(power), region], dim=1)


def _cosine(x: Tensor, y: Tensor) -> Tensor:
    x, y = x.flatten(1), y.flatten(1)
    scale = torch.linalg.vector_norm(x, dim=1) * torch.linalg.vector_norm(y, dim=1)
    return (x * y).sum(1) / scale.clamp(min=EPS)


def _level(power: Tensor, band: slice) -> Tensor:
    return power[:, band].contiguous().mean(dim=(1, 2))


def _rms(waves: Tensor) -> Tensor:
    return (waves.square().mean(1) + EPS).sqrt()


@torch.inference_mode()
def relation(waves: Tensor, vocals: Tensor, residual: Tensor) -> Tensor:
    """B2-XV, the 27-D cross-view comparison, not the original B2-CB row."""
    error = waves - (vocals + residual)
    x, v, n, e = _power(torch.cat([waves, vocals, residual, error])).chunk(4)
    b_x, b_v, b_n = [torch.stack([_level(p, band) for band in _BANDS], 1) for p in (x, v, n)]
    upper = slice(192, 256)
    flatness = (e + EPS).log().mean(1).exp() / (e.mean(1) + EPS)
    correlations = [_correlation(a, b) for a, b in zip(_envelopes(v), _envelopes(n), strict=True)]
    values = [
        _rms(residual) / _rms(vocals),
        _rms(residual) / _rms(waves),
        *(b_n / b_x.clamp(min=EPS)).unbind(1),
        _level(n, _BANDS[-1]) / _level(x, _BANDS[-1]).clamp(min=EPS),
        _level(n, upper) / _level(x, upper).clamp(min=EPS),
        *((b_n + EPS).log() - (b_v + EPS).log()).unbind(1),
        _cosine(vocals, residual),
        _cosine((v + EPS).log(), (n + EPS).log()),
        *correlations,
        _rms(error) / _rms(waves),
        error.abs().amax(1) / waves.abs().amax(1).clamp(min=EPS),
        _level(e, _BANDS[-1]) / _level(x, _BANDS[-1]).clamp(min=EPS),
        _level(e, upper) / _level(x, upper).clamp(min=EPS),
    ]
    return torch.cat([torch.stack(values, 1), _stats(flatness)], dim=1)
