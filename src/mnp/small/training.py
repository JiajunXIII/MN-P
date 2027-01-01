"""Retrain one Table 3 arm on its original bounded mixed split."""

from __future__ import annotations

import argparse
import logging

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..checkpoint_io import PENDING
from ..data import Stats
from ..metrics import operating_point
from ..run_info import record_environment, seed_process
from ..separation import ResidualSeparator
from ..weights import Encoder
from .batches import Batches, residual_kind, select_stats
from .splits import SmallInputs, subset
from .states import Config, checkpoint, make_head, restore, save_best

LOG = logging.getLogger(__name__)


def run_epoch(
    cfg: Config,
    encoder: Encoder,
    head: nn.Module,
    loader: DataLoader,
    batches: Batches,
    stats: Stats | None,
    optimizer: torch.optim.Optimizer | None,
) -> tuple[float, float | None]:
    training = optimizer is not None
    head.train(training)
    total = 0.0
    seen = 0
    scores, labels = [], []
    with torch.set_grad_enabled(training):
        for idx in tqdm(
            loader, desc=f"{cfg.system} {'train' if training else 'dev'}", mininterval=10
        ):
            wave, residual, y = batches.read(idx, cfg.system == "mn-s")
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            layers = encoder(wave)
            aux = residual if cfg.system == "mn-s" else batches.pooled(idx, stats)
            logits = head(layers, aux)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite Table 3 loss")
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            else:
                scores.append(torch.sigmoid(logits.float().cpu()).numpy())
                labels.append(y.cpu().numpy())
            total += float(loss.detach()) * len(y)
            seen += len(y)
    threshold = (
        None if training else operating_point(np.concatenate(labels), np.concatenate(scores))[2]
    )
    return total / seen, threshold


def train(args: argparse.Namespace) -> None:
    if not args.resume and args.output.exists():
        raise FileExistsError("Choose a new Table 3 output directory or use --resume")
    source = residual_kind(args, args.system == "mn-s")
    inputs = SmallInputs.load(args.inputs, args.seed, args.system == "mn-p")
    cfg = Config(args.system, args.seed, args.smoke, inputs.feature_hash, source)
    stats = select_stats(inputs, cfg.smoke)
    separator = ResidualSeparator(args.demucs) if args.demucs else None
    batches = Batches(inputs, args.audio, args.device, args.no_vocals, separator)
    # The small experiment uses the global PyTorch shuffle stream, unlike Table 2.
    train_loader = DataLoader(
        subset(inputs.rows, "train", cfg.smoke), batch_size=cfg.batch_size, shuffle=True
    )
    dev_loader = DataLoader(
        subset(inputs.rows, "dev", cfg.smoke), batch_size=cfg.batch_size, shuffle=False
    )
    seed_process(cfg.seed, "highest")
    encoder = Encoder(args.xlsr).to(args.device).eval()
    head = make_head(cfg.system).to(args.device)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    if args.resume:
        history = restore(args.output, cfg, head, optimizer, args.device)
    else:
        history = []
        args.output.mkdir(parents=True, exist_ok=False)
        record_environment(
            args.output,
            {
                **cfg.identity(),
                "optimizer": "AdamW",
                "objective": "unweighted_binary_cross_entropy_with_logits",
                "sampling": "torch_shuffle",
                "workers": 0,
                "train_rows": len(train_loader.dataset),
                "dev_rows": len(dev_loader.dataset),
            },
            args.device,
        )
    best = min((row["dev_loss"] for row in history if row["improved"]), default=float("inf"))
    stale = history[-1]["stale"] if history else 0
    for epoch in range(len(history) + 1, cfg.epochs + 1):
        if stale >= cfg.patience:
            break
        loss, _ = run_epoch(cfg, encoder, head, train_loader, batches, stats, optimizer)
        dev, threshold = run_epoch(cfg, encoder, head, dev_loader, batches, stats, None)
        if threshold is None:
            raise RuntimeError("No development scores")
        improved = dev < best - cfg.improvement
        stale = 0 if improved else stale + 1
        if improved:
            best = dev
            save_best(args.output / PENDING, head, cfg, threshold, stats)
        history.append(
            {
                "epoch": epoch,
                "train_loss": loss,
                "dev_loss": dev,
                "threshold": threshold,
                "improved": improved,
                "stale": stale,
            }
        )
        LOG.info("%s", history[-1])
        checkpoint(args.output, cfg, head, optimizer, history, args.device, improved=improved)
    LOG.info(
        "Table 3 %s seed %d best dev loss %.8g%s",
        cfg.system,
        cfg.seed,
        best,
        " (smoke only)" if cfg.smoke else "",
    )
