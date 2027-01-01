"""Build, train and evaluate the three small-split Table 3 systems."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import torch

from ..data import SEEDS
from ..protocol import SMALL_SYSTEMS


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    verify = commands.add_parser("verify", help="Check split metadata without training or scoring")
    verify.add_argument("--inputs", type=Path, required=True, help="Root of the three seed folders")
    verify.add_argument("--system", choices=SMALL_SYSTEMS, help="Default checks all arms")
    verify.add_argument("--audio", type=Path, help="Optional fixed-length WAV root to audit")
    verify.add_argument("--no-vocals", type=Path, help="Optional no-vocals WAV root to audit")
    build = commands.add_parser("build", help="Sample the Table 3 lists and optionally extract B2")
    train = commands.add_parser("train", help="Train one arm and seed without test data")
    evaluate = commands.add_parser(
        "evaluate", help="Score new Table 3 checkpoints on their test sets"
    )
    for sub in (build, train, evaluate):
        sub.add_argument("--output", type=Path, required=True)
        sub.add_argument(
            "--device",
            choices=("cuda", "cpu"),
            default="cuda" if torch.cuda.is_available() else "cpu",
        )
        source = sub.add_mutually_exclusive_group()
        source.add_argument("--no-vocals", type=Path, help="Mirrored tree of 4 s no-vocals WAVs")
        source.add_argument(
            "--demucs", type=Path, help="Local HTDemucs directory for online separation"
        )
        if sub is build:
            source.add_argument("--features", type=Path, help="Full 519141-row B2-NV matrix")
        else:
            sub.add_argument(
                "--inputs", type=Path, required=True, help="Root with one subdirectory per seed"
            )
            sub.add_argument("--xlsr", type=Path, required=True)
            sub.add_argument(
                "--smoke",
                action="store_true",
                help="Use 16 examples per split, no performance results",
            )
        sub.add_argument(
            "--audio",
            type=Path,
            required=sub is not build,
            help="Root of the original 4 s WAV tree",
        )
    build.add_argument("--runtime", type=Path, required=True)
    build.add_argument(
        "--save-no-vocals", type=Path, help="New residual directory for 14434 unique recordings"
    )
    train.add_argument("--system", choices=SMALL_SYSTEMS, required=True)
    train.add_argument("--seed", type=int, choices=SEEDS, required=True)
    train.add_argument(
        "--resume", action="store_true", help="Resume from the latest completed epoch"
    )
    evaluate.add_argument("--weights", type=Path, nargs="+", required=True)
    return parser.parse_args(argv)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    if args.action == "verify":
        from .verify import verify

        verify(args)
    elif args.action == "build":
        from .build import build

        build(args)
    elif args.action == "train":
        from .training import train

        train(args)
    else:
        from .evaluation import evaluate

        evaluate(args)


if __name__ == "__main__":
    main()
