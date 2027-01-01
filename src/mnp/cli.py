"""Score one recording using a local detector and frozen XLS-R-300M."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import torch

    from .weights import Detector

LOG = logging.getLogger(__name__)


def _read_cached(
    args: argparse.Namespace, detector: Detector
) -> tuple[torch.Tensor, torch.Tensor | None]:
    import torch

    from .data import Inputs, read_audio

    if args.audio_root is None:
        raise ValueError("--row needs --audio-root")
    if args.demucs or args.no_vocals:
        raise ValueError("Cached rows already contain B2. Omit --demucs and --no-vocals.")
    data = Inputs.resolve(args.inputs, args.manifest, args.recomputed)
    detector.validate_inputs(data)
    index = next((i for i, r in enumerate(data.rows) if r.id == args.row), None)
    if index is None:
        raise ValueError(f"Unknown runtime row {args.row}")
    audio = read_audio(args.audio_root / data.rows[index].path)
    features = None if data.b2 is None else torch.from_numpy(data.b2[index : index + 1].copy())
    return torch.from_numpy(audio[None]), features


def _read_file(args: argparse.Namespace, uses_b2: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
    import torch

    from .data import read_audio
    from .residual import extract_b2, separate
    from .separation import prepare_audio

    if args.inputs or args.audio_root or args.recomputed or args.manifest:
        raise ValueError("Use --row to select a manifest example")
    wave = prepare_audio(args.audio)
    if wave.abs().max() < 0.03 or wave.square().mean().sqrt() < 0.01:
        LOG.warning("Low energy. This clip falls outside the paper's screening thresholds.")
    if not uses_b2:
        if args.demucs or args.no_vocals:
            raise ValueError("M0 uses no residual. Omit --demucs and --no-vocals.")
        return wave, None
    if args.no_vocals:
        residual = torch.from_numpy(read_audio(args.no_vocals)[None]).to(args.device)
    elif args.demucs:
        residual = separate(wave.to(args.device), args.demucs)
    else:
        raise ValueError("MN-P needs --demucs DIR or an aligned --no-vocals WAV")
    return wave, extract_b2(residual).cpu()


def predict(args: argparse.Namespace) -> dict[str, object]:
    import torch

    from .weights import Encoder, load_head

    if args.device == "auto":
        args = argparse.Namespace(
            **{**vars(args), "device": "cuda" if torch.cuda.is_available() else "cpu"}
        )
    detector = load_head(args.weights)
    if detector.smoke:
        raise ValueError("Training smoke weights can only be used with mnp.evaluate --smoke")
    if args.row is not None:
        wave, b2 = _read_cached(args, detector)
    else:
        wave, b2 = _read_file(args, detector.head.uses_b2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.deterministic = True
    encoder = Encoder(args.xlsr).to(args.device).eval()
    detector.head.to(args.device)
    with torch.inference_mode():
        score = float(detector.scores(encoder(wave.to(args.device)), b2)[0])
    if not np.isfinite(score):
        raise ValueError("Invalid detector score")
    return {
        "system": detector.head.name,
        "seed": detector.seed,
        "spoof_score": score,
        "dev_threshold": detector.threshold,
        "decision": "fake" if score >= detector.threshold else "bona_fide",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path, help="Detector .safetensors file")
    parser.add_argument("--xlsr", required=True, type=Path, help="Pinned local XLS-R directory")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--audio", type=Path, help="One recording. Uses its first 4 s or repeats a shorter clip."
    )
    source.add_argument(
        "--row", type=int, help="Original runtime row id from the portable manifest"
    )
    residual = parser.add_mutually_exclusive_group()
    residual.add_argument("--demucs", type=Path, help="Directory with HTDemucs weights")
    residual.add_argument("--no-vocals", type=Path, help="Aligned 4 s, 16 kHz no-vocals WAV")
    stored = parser.add_mutually_exclusive_group()
    stored.add_argument("--inputs", type=Path, help="Folder with the paper manifest and B2")
    stored.add_argument("--manifest", type=Path, help="Table 2 manifest alone for M0")
    parser.add_argument(
        "--recomputed", action="store_true", help="Use locally generated B2 for --row"
    )
    parser.add_argument("--audio-root", type=Path, help="Root of the fixed-length WAV tree")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        result = predict(parser.parse_args())
    except ImportError as exc:
        parser.error(
            f'Install the model and audio extras with pip install -e ".[model,audio]". {exc}'
        )
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    json.dump(result, sys.stdout, indent=2, allow_nan=False)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
