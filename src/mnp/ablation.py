"""Evaluate the MN-S frame-sequence arm of Table 3 on its own three test splits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import Tensor, nn
from tqdm import tqdm

from .aasist import W2VAASISTBackend
from .data import CU, SEEDS, Row, read_audio, read_rows, sha256
from .metrics import evaluate
from .model import LAYERS, B2FeatureEncoder, CrossViewGate, TokenLevelMoEF
from .separation import ResidualSeparator, validate_waveforms
from .weights import XLSR_REVISION, Encoder

MANIFEST_HASH = {
    3407: "5392f6c1cae30ea3e15d682a9c596cce0fbcd251aadee5ce261700420688c45d",
    3411: "443f6fcd47fb37b978baab2f2176c51b59cf6827a8565bd3c85e4ec249df368a",
    3417: "647c8afa9fa76c8604bf23b6b30b50b239c8652413dbcf0de04068e879dd063f",
}
MODEL_HASH = {
    3407: "ad32c74fd2ddc8adaf7aa0a2ea59b0505216424c3e0529dba9d3657812f2dc5b",
    3411: "76ecedd791b1760a728b76fe09b98dc5dce2eb4f67274a7e0845ac1092c9f1c1",
    3417: "26dc62ef4a1fcb7ba85f607aeb28986bf14a448e1c8bca798a07e63f8e472d9b",
}


def _frequency_stats(values: Tensor) -> Tensor:
    q = torch.tensor((0.25, 0.5, 0.75), device=values.device, dtype=values.dtype)
    quartiles = torch.quantile(values, q, dim=1)
    return torch.stack(
        (
            values.mean(dim=1),
            values.std(dim=1, unbiased=False),
            values.amin(dim=1),
            values.amax(dim=1),
            *quartiles.unbind(0),
            torch.diff(values, dim=1).abs().mean(dim=1),
        ),
        dim=-1,
    )


@torch.no_grad()
def extract_frames(waves: Tensor) -> Tensor:
    """Transform a no-vocals batch to 397 frames of 44 features, without pooling time."""
    validate_waveforms(waves)
    eps = 1e-8
    # Build on CPU as in the archived frontend, then move to the selected device.
    window = torch.hann_window(400).to(waves.device)
    frequencies = torch.fft.rfftfreq(512, d=1 / 16000).to(waves.device)
    masks = [
        (frequencies >= lo) & (frequencies < hi)
        for lo, hi in ((0, 2000), (2000, 4000), (4000, 8000))
    ]
    stft = torch.stft(
        waves.float(),
        n_fft=512,
        hop_length=160,
        win_length=400,
        window=window,
        center=False,
        return_complex=True,
    )
    power = stft.abs().pow(2).add(eps)
    log_power = power.log()
    padded = F.pad(log_power.unsqueeze(1), (2, 2, 2, 2), mode="reflect")
    residual = log_power - F.avg_pool2d(padded, kernel_size=(5, 5), stride=1).squeeze(1)
    bands = torch.stack([power[:, m, :].mean(1).add(eps).log() for m in masks], dim=1)
    low, mid, high = bands.unbind(1)
    total = torch.logaddexp(torch.logaddexp(low, mid), high)
    relations = torch.stack((high - low, high - mid, high - total, mid - low), dim=-1)
    deltas = torch.diff(bands, dim=2, prepend=bands[:, :, :1]).transpose(1, 2)
    stats = torch.cat([_frequency_stats(residual[:, m, :]) for m in masks], dim=-1)
    norm = frequencies / frequencies.max()
    centered = norm - norm.mean()
    slope = (log_power * centered.view(1, -1, 1)).sum(1) / centered.square().sum()
    flatness = log_power.mean(1).exp() / power.mean(1).clamp_min(eps)
    frames = torch.cat(
        (
            bands.transpose(1, 2),
            relations,
            deltas,
            stats,
            slope.unsqueeze(-1),
            flatness.unsqueeze(-1),
            _frequency_stats(log_power),
        ),
        dim=-1,
    )
    if frames.shape[1:] != (397, 44) or not torch.isfinite(frames).all():
        raise ValueError("Invalid MN-S residual frame output")
    return frames.contiguous()


class FrameProjector(B2FeatureEncoder):
    """Project each frame before resizing to the XLS-R grid."""

    def __init__(self) -> None:
        super().__init__(44, 256, 1024)

    def forward(self, frames: Tensor) -> Tensor:
        if frames.ndim != 3 or frames.shape[1:] != (397, 44):
            raise ValueError("Expected [B,397,44] residual features")
        channel_first = self.net(frames).transpose(1, 2)
        aligned = F.interpolate(channel_first, size=199, mode="linear", align_corners=False)
        return aligned.transpose(1, 2).contiguous()


class SequenceHead(nn.Module):
    """Trainable MN-S layers with the same checkpoint keys as the original model."""

    def __init__(self) -> None:
        super().__init__()
        self.moef = TokenLevelMoEF(len(LAYERS), 1024, 4, 128, 2, True)
        self.b2_encoder = FrameProjector()
        self.cross_view_gate = CrossViewGate(1024, 128, 0)
        self.detector = W2VAASISTBackend()

    def forward(self, layers: Tensor, residual: Tensor) -> Tensor:
        if layers.shape != (len(residual), len(LAYERS), 199, 1024):
            raise ValueError("Expected one [10,199,1024] XLS-R stack per residual")
        speech = self.moef(layers, layers[:, -1])["fused_sequence"]
        auxiliary = self.b2_encoder(extract_frames(residual))
        combined = self.cross_view_gate(speech, auxiliary)["fused_sequence"]
        return self.detector(combined).reshape(-1)


def load_bundle(directory: Path, seed: int) -> tuple[SequenceHead, list[Row], float]:
    manifest = directory / f"test-{seed}.csv"
    weights = directory / f"mn-s-{seed}.safetensors"
    if sha256(manifest) != MANIFEST_HASH[seed] or sha256(weights) != MODEL_HASH[seed]:
        raise ValueError(f"SHA-256 mismatch in MN-S bundle for seed {seed}")
    rows = read_rows(manifest)
    with safe_open(str(weights), framework="pt", device="cpu") as source:
        meta = json.loads(source.metadata()["provenance"])
        keys = source.keys()
        state = {k: source.get_tensor(k) for k in keys}
    if (
        meta["seed"] != seed
        or meta["manifest"] != MANIFEST_HASH[seed]
        or meta["xlsr_revision"] != XLSR_REVISION
        or meta["format"] != "mn-s-v1"
    ):
        raise ValueError("MN-S weights and test manifest do not match")
    if not 0 <= meta["threshold"] <= 1.000001:
        raise ValueError("Invalid MN-S threshold")
    head = SequenceHead()
    head.load_state_dict(state, strict=True)
    return head.eval(), rows, meta["threshold"]


def _batch(directory: Path, rows: list[Row], device: str) -> Tensor:
    waves = np.stack([read_audio(directory / r.path) for r in rows])
    return torch.from_numpy(waves).to(device)


@torch.inference_mode()
def score_split(
    args: argparse.Namespace, seed: int, encoder: Encoder, separator: ResidualSeparator | None
) -> dict:
    head, rows, threshold = load_bundle(args.bundle, seed)
    head.to(args.device)
    if args.smoke:
        rows = rows[:4]
    scores = []
    for offset in tqdm(range(0, len(rows), 4), desc=f"MN-S {seed}", mininterval=10):
        part = rows[offset : offset + 4]
        wave = _batch(args.audio, part, args.device)
        residual = separator(wave) if separator else _batch(args.no_vocals, part, args.device)
        logits = head(encoder(wave), residual).cpu().float()
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite MN-S output")
        scores.extend(torch.sigmoid(logits).tolist())
    if args.smoke:
        return {"rows": len(scores), "scores": scores}
    labels = np.array([r.label for r in rows])
    cu = np.array([r.bucket == CU for r in rows])
    metrics = evaluate(labels, np.asarray(scores), cu, threshold)
    return {
        "rows": len(rows),
        "threshold": threshold,
        "cu_eer": 100 * metrics["cu_eer"],
        "cu_fake_miss": 100 * metrics["cu_fake_miss"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "audio", "xlsr"):
        parser.add_argument("--" + name, type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--no-vocals", type=Path, help="Root of the fixed no-vocals WAV tree")
    source.add_argument("--demucs", type=Path, help="Regenerate residuals using local HTDemucs")
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--seed", type=int, choices=SEEDS, help="One seed only (default: all three)"
    )
    parser.add_argument("--smoke", action="store_true", help="Run the first four pairs only")
    parser.add_argument("--output", type=Path, help="Optional new JSON results file")
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Choose a new output file")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.deterministic = True
    seeds = (args.seed,) if args.seed else SEEDS
    encoder = Encoder(args.xlsr).to(args.device).eval()
    separator = ResidualSeparator(args.demucs) if args.demucs else None
    runs = {s: score_split(args, s, encoder, separator) for s in seeds}
    report = {
        "smoke": args.smoke,
        "residual": "recomputed" if separator else "cached",
        "device": args.device,
        "torch": str(torch.__version__),
        "runs": runs,
    }
    if not args.smoke and len(runs) == 3:
        report["three_seed_mean_percent"] = {
            metric: float(np.mean([run[metric] for run in runs.values()]))
            for metric in ("cu_eer", "cu_fake_miss")
        }
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(text)
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
