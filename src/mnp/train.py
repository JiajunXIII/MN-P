"""Retrain one detector on the frozen paper split without touching the test audio."""

from __future__ import annotations

import argparse
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .checkpoint_io import PENDING, commit_progress, committed_best, write_history
from .data import PAPER_FILES, SEEDS, AudioRows, Inputs, Stats, fit_stats, standardize
from .metrics import operating_point
from .model import SYSTEMS, Head
from .run_info import record_environment, seed_process
from .weights import XLSR_REVISION, Encoder, load_head, save_head

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Training:
    system: str
    seed: int
    smoke: bool
    feature_hash: str = PAPER_FILES["b2.npy"]
    workers: int = 4
    epochs: int = 10
    patience: int = 5
    batch_size: int = 8
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    improvement: float = 1e-8
    pos_weight: float = 5160 / 45598


def epoch_order(n: int, seed: int, epoch: int) -> list[int]:
    """Use the archived one-based epoch order, retaining the last partial batch."""
    if epoch < 1:
        raise ValueError("Epochs start at one")
    return np.random.default_rng(seed + epoch).permutation(n).tolist()


def subset(inputs: Inputs, split: str, smoke: bool) -> np.ndarray:
    if split not in ("train", "dev"):
        raise ValueError("Only training and validation are used for fitting")
    indices = inputs.select(split)
    if not smoke:
        return indices
    labels = np.array([inputs.rows[i].label for i in indices])
    return np.concatenate([indices[labels == label][:8] for label in (0, 1)])


def pass_once(
    encoder: Encoder,
    head: Head,
    data: DataLoader,
    stats: Stats,
    criterion: nn.Module,
    device: str,
    optimizer: torch.optim.Optimizer | None,
) -> tuple[float, float | None]:
    training = optimizer is not None
    head.train(training)
    loss_sum, count = 0.0, 0
    targets, scores = [], []
    with torch.set_grad_enabled(training):
        for wave, features, labels in tqdm(
            data, desc="train" if training else "dev", mininterval=10
        ):
            if training:
                optimizer.zero_grad(set_to_none=True)
            b2 = (
                torch.from_numpy(standardize(features.numpy(), *stats)).to(device)
                if head.uses_b2
                else None
            )
            layers = encoder(wave.to(device, non_blocking=True))
            logits = head(layers, b2)
            loss = criterion(logits, labels.to(device, dtype=torch.float32))
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss")
            if training:
                loss.backward()
                optimizer.step()
            else:
                scores.append(torch.sigmoid(logits.float().cpu()).numpy())
                targets.append(labels.numpy())
            loss_sum += float(loss.detach()) * len(labels)
            count += len(labels)
    threshold = (
        None if training else operating_point(np.concatenate(targets), np.concatenate(scores))[2]
    )
    return loss_sum / count, threshold


def resume_run(
    output: Path, cfg: Training, head: Head, optimizer: torch.optim.Optimizer, device: str
) -> list[dict]:
    state = torch.load(output / "latest.pt", map_location="cpu", weights_only=True)
    if (
        state["config"] != asdict(cfg)
        or state["device"] != device
        or state["inputs"] != {**PAPER_FILES, "b2.npy": cfg.feature_hash}
    ):
        raise ValueError("Resume requires the original configuration, data and device type")
    best = load_head(committed_best(output, state))
    latest_best = next((row for row in reversed(state["history"]) if row["improved"]), None)
    if (
        latest_best is None
        or best.threshold != latest_best["threshold"]
        or best.head.name != cfg.system
        or best.seed != cfg.seed
        or best.smoke != cfg.smoke
        or best.feature_hash != cfg.feature_hash
    ):
        raise ValueError("Best checkpoint does not match the resume request")
    head.load_state_dict(state["head"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["cpu_rng"])
    if device == "cuda":
        torch.cuda.set_rng_state(state["cuda_rng"])
    write_history(output, state["history"])
    return state["history"]


def checkpoint(
    directory: Path,
    cfg: Training,
    head: Head,
    optimizer: torch.optim.Optimizer,
    history: list[dict],
    device: str,
    improved: bool = False,
) -> None:
    state = {
        "config": asdict(cfg),
        "device": device,
        "inputs": {**PAPER_FILES, "b2.npy": cfg.feature_hash},
        "history": history,
        "head": head.state_dict(),
        "optimizer": optimizer.state_dict(),
        "cpu_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state() if device == "cuda" else None,
    }
    commit_progress(directory, state, improved=improved)


def run(args: argparse.Namespace) -> None:
    inputs = Inputs.resolve(args.inputs, args.manifest, args.recomputed)
    needs_b2 = args.system.startswith("mn-p-")
    if needs_b2 and inputs.b2 is None:
        raise ValueError("MN-P training requires --inputs with 127-D B2 features")
    cfg = Training(
        args.system,
        args.seed,
        args.smoke,
        feature_hash=inputs.feature_hash,
        workers=args.workers,
        epochs=1 if args.smoke else 10,
    )
    if args.workers < 0:
        raise ValueError("Use a non-negative worker count")
    seed_process(cfg.seed, "high")
    LOG.info("Run settings %s", asdict(cfg))
    if not args.resume and args.output.exists():
        raise FileExistsError("Choose a new output directory or pass --resume")
    train_idx = subset(inputs, "train", cfg.smoke)
    dev_idx = subset(inputs, "dev", cfg.smoke)
    stats = (
        fit_stats(inputs.b2[train_idx])
        if needs_b2
        else (np.zeros(127, dtype=np.float32), np.ones(127, dtype=np.float32))
    )
    train = AudioRows(inputs, train_idx, args.audio)
    dev = AudioRows(inputs, dev_idx, args.audio)
    options = {
        "batch_size": cfg.batch_size,
        "num_workers": args.workers,
        "pin_memory": args.device == "cuda",
    }
    dev_loader = DataLoader(dev, shuffle=False, **options)
    encoder = Encoder(args.xlsr).to(args.device).eval()
    head = Head(cfg.system).to(args.device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([cfg.pos_weight], device=args.device))
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    history = []
    if args.resume:
        history = resume_run(args.output, cfg, head, optimizer, args.device)
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        contract = {
            **asdict(cfg),
            "xlsr": XLSR_REVISION,
            "manifest_sha256": PAPER_FILES["manifest.csv"],
        }
        record_environment(args.output, contract, args.device)
    best = min((row["dev_loss"] for row in history if row["improved"]), default=float("inf"))
    stale = history[-1]["stale"] if history else 0
    # Match the original independent worker seed stream. Waveform reads are deterministic.
    worker_rng = torch.Generator().manual_seed(cfg.seed)
    for _ in history:
        torch.empty((), dtype=torch.int64).random_(generator=worker_rng)
    for epoch in range(len(history) + 1, cfg.epochs + 1):
        if stale >= cfg.patience:
            break
        loader = DataLoader(
            train, sampler=epoch_order(len(train), cfg.seed, epoch), generator=worker_rng, **options
        )
        loss, _ = pass_once(encoder, head, loader, stats, criterion, args.device, optimizer)
        dev_loss, threshold = pass_once(
            encoder, head, dev_loader, stats, criterion, args.device, None
        )
        improved = dev_loss < best - cfg.improvement
        stale = 0 if improved else stale + 1
        if improved:
            best = dev_loss
            save_head(
                args.output / PENDING,
                head,
                cfg.seed,
                threshold,
                stats,
                smoke=cfg.smoke,
                feature_hash=cfg.feature_hash,
            )
        record = {
            "epoch": epoch,
            "train_loss": loss,
            "dev_loss": dev_loss,
            "threshold": threshold,
            "improved": improved,
            "stale": stale,
        }
        LOG.info("%s", record)
        history.append(record)
        checkpoint(args.output, cfg, head, optimizer, history, args.device, improved=improved)
    LOG.info("Finished %s run. Best dev loss %.8g", "smoke" if cfg.smoke else "training", best)


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", choices=SYSTEMS, default="mn-p-aasist")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--inputs", type=Path, help="Folder with manifest.csv, b2.npy and inputs.json"
    )
    source.add_argument("--manifest", type=Path, help="Table 2 manifest alone for M0")
    for key in ("audio", "xlsr", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--smoke", action="store_true", help="One epoch on 16 train and 16 dev samples"
    )
    parser.add_argument(
        "--recomputed", action="store_true", help="Expect locally regenerated residuals"
    )
    parser.add_argument(
        "--resume", action="store_true", help="Resume after the most recent completed epoch"
    )
    return parser


def main() -> None:
    parser = make_parser()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
