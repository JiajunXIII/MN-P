"""Train the comparison systems or evaluate their Table 2 checkpoints."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch

from ..data import SEEDS
from .models import SYSTEMS


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Train one baseline and one seed")
    evaluate = commands.add_parser("evaluate", help="Score one or more two-logit detectors")
    for command in (train, evaluate):
        command.add_argument(
            "--manifest", required=True, type=Path, help="Frozen Table 2 manifest.csv"
        )
        command.add_argument(
            "--audio", required=True, type=Path, help="Root of the fixed four-second WAV tree"
        )
        command.add_argument(
            "--xlsr", required=True, type=Path, help="Pinned local XLS-R directory"
        )
        command.add_argument("--output", required=True, type=Path)
        command.add_argument(
            "--device",
            choices=("cuda", "cpu"),
            default="cuda" if torch.cuda.is_available() else "cpu",
        )
        command.add_argument("--workers", type=int, default=0)
        command.add_argument("--smoke", action="store_true", help="Small diagnostic subset only")
        command.add_argument("--quiet", action="store_true", help="Disable progress bars")
    train.add_argument("--system", choices=SYSTEMS, required=True)
    train.add_argument("--seed", type=int, choices=SEEDS, required=True)
    train.add_argument("--resume", action="store_true", help="Continue from latest.pt")
    evaluate.add_argument("--weights", type=Path, nargs="+", required=True)
    return parser


def main() -> None:
    parser = make_parser()
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("--workers must be non-negative")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.command == "train":
        from .training import run_training

        run_training(args)
    else:
        from .evaluation import run_evaluation

        run_evaluation(args)


if __name__ == "__main__":
    main()
