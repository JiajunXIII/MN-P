"""Offline HTDemucs separation for a batch of fixed-length 16 kHz waveforms."""

from __future__ import annotations

import hashlib
import io
from fractions import Fraction
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch import Tensor, nn

_FILENAME = "955717e8-8726e21a.th"
_SHA256 = "8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4"


def validate_waveforms(waveforms: Tensor) -> None:
    if waveforms.ndim != 2 or waveforms.shape[1] != 64_000 or not waveforms.shape[0]:
        raise ValueError("Expected a nonempty [batch, 64000] tensor of mono waveforms")
    if not waveforms.is_floating_point() or not torch.isfinite(waveforms).all():
        raise ValueError("Audio samples must be finite floating-point amplitudes")


def _roundtrip_pcm16(samples: np.ndarray) -> Tensor:
    rows = []
    for row in samples:
        buffer = io.BytesIO()
        sf.write(buffer, row, 16_000, format="WAV", subtype="PCM_16")
        buffer.seek(0)
        rows.append(sf.read(buffer, dtype="float32")[0])
    return torch.from_numpy(np.stack(rows))


def prepare_audio(path: Path) -> Tensor:
    """Prepare one file as a CPU float32 [1, 64000] PCM16-grid waveform."""
    samples, rate = sf.read(str(path), dtype="float32")
    if not samples.size:
        raise ValueError("Cannot prepare an empty audio file")
    if not np.isfinite(samples).all():
        raise ValueError("Audio samples must be finite")
    if samples.ndim == 2:
        samples = samples.mean(axis=1, dtype=np.float32)
    if rate != 16_000:
        from torchaudio.functional import resample

        samples = resample(torch.from_numpy(samples)[None], rate, 16_000)[0].numpy()
    if samples.size < 64_000:
        samples = np.tile(samples, (64_000 + samples.size - 1) // samples.size)
    fixed = samples[None, :64_000]
    if not np.isfinite(fixed).all():
        raise ValueError("Audio preparation produced non-finite samples")
    return _roundtrip_pcm16(fixed)


def _load_model(model_dir: Path) -> nn.Module:
    """Accept only the fixed single-model HTDemucs package used for the cache."""
    path = model_dir / _FILENAME
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != _SHA256:
        raise ValueError(f"HTDemucs SHA-256 mismatch for {path}")
    try:
        from demucs.htdemucs import HTDemucs
    except ImportError as exc:
        raise ImportError("Install the optional Demucs dependencies for raw audio") from exc

    # The official .th file stores the model class and NumPy scalars. Keep
    # weights-only loading enabled and scope the allowlist to this one file.
    allowed = [
        HTDemucs,
        Fraction,
        (np.core.multiarray.scalar, "numpy.core.multiarray.scalar"),
        np.dtype,
        type(np.dtype(np.float64)),
    ]
    with torch.serialization.safe_globals(allowed):
        package = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    model = HTDemucs(*package["args"], **package["kwargs"])
    model.load_state_dict(package["state"], strict=True)
    return model.eval().requires_grad_(False)


def _to_mono(stems: Tensor) -> Tensor:
    """Downmix, resample and correct small length discrepancies on the right."""
    from torchaudio.functional import resample

    mono = resample(stems.float().mean(dim=1), 44_100, 16_000)
    offset = 64_000 - mono.shape[-1]
    if abs(offset) > 32:
        raise ValueError(f"Unexpected HTDemucs output length {mono.shape[-1]}")
    if offset > 0:
        return torch.nn.functional.pad(mono, (0, offset))
    return mono[:, :64_000]


def _shared_gain_pcm16(vocals: Tensor, residual: Tensor) -> Tensor:
    """Match the shared anti-clipping gain and the original WAV cache boundary."""
    peak = torch.maximum(vocals.abs().amax(1), residual.abs().amax(1)).double()
    if not torch.isfinite(peak).all():
        raise ValueError("Non-finite output from HTDemucs")
    gain = torch.where(peak > 1.0, 0.999 / peak, 1.0)
    samples = (residual.double() * gain[:, None]).float().cpu().numpy()
    return _roundtrip_pcm16(samples).to(device=residual.device)


class ResidualSeparator:
    """Reuse the same local HTDemucs model for successive batches."""

    def __init__(self, model_dir: Path) -> None:
        self.model = _load_model(Path(model_dir))

    @torch.no_grad()
    def __call__(self, waveforms: Tensor) -> Tensor:
        """Return PCM16-quantized residuals on the input tensor's device."""
        vocals, residual = self._stems(waveforms)
        return _shared_gain_pcm16(vocals, residual).to(waveforms.device)

    @torch.no_grad()
    def both(self, waveforms: Tensor) -> tuple[Tensor, Tensor]:
        """Return vocals and no-vocals on the same PCM16 grid for Table 1."""
        vocals, residual = self._stems(waveforms)
        return (
            _shared_gain_pcm16(residual, vocals).to(waveforms.device),
            _shared_gain_pcm16(vocals, residual).to(waveforms.device),
        )

    def _stems(self, waveforms: Tensor) -> tuple[Tensor, Tensor]:
        from demucs.apply import apply_model
        from demucs.audio import convert_audio

        validate_waveforms(waveforms)
        # The original cache pipeline resampled on CPU and ran the model on GPU.
        stereo = waveforms.float().cpu().unsqueeze(1).repeat(1, 2, 1)
        stereo = convert_audio(stereo, 16_000, 44_100, 2)
        reference = stereo.mean(dim=1)
        mean = reference.mean(dim=1)[:, None, None]
        scale = (reference.std(dim=1) + 1e-8)[:, None, None]
        estimates = apply_model(
            self.model,
            (stereo - mean) / scale,
            segment=7.8,
            shifts=0,
            split=True,
            overlap=0.25,
            device=waveforms.device,
            num_workers=0,
            progress=False,
        )
        estimates = estimates.cpu() * scale[:, None] + mean[:, None]
        sources = list(self.model.sources)
        non_vocal = [i for i, name in enumerate(sources) if name != "vocals"]
        vocals = _to_mono(estimates[:, sources.index("vocals")])
        residual = _to_mono(estimates[:, non_vocal].sum(dim=1))
        return vocals, residual


def separate(waveforms: Tensor, model_dir: Path) -> Tensor:
    """Separate one [batch, 64000] batch with local weights and no downloads."""
    validate_waveforms(waveforms)
    return ResidualSeparator(model_dir)(waveforms)
