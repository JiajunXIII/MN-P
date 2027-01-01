"""Fit one Table 2 comparison system without using test audio for model selection."""

from __future__ import annotations

import argparse
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..checkpoint_io import PENDING
from ..data import PAPER_FILES, SEEDS, Row, load_manifest
from ..metrics import operating_point
from ..run_info import record_environment, seed_process
from ..train import epoch_order
from ..weights import XLSR_REVISION
from .checkpoint import restore_progress, save_detector, save_progress
from .evaluation import Recordings
from .models import CSAM, SYSTEMS, AllLayers, Baseline, fake_scores, feature_views
from .optimization import FAKE_WEIGHT, balanced_batches, sam_perturbation, weighted_ce

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Config:
    """The comparison protocol fixes the sampler, loss and backbone per arm."""

    system: str
    seed: int
    device: str
    workers: int
    smoke: bool
    batch_size: int = 8
    epochs: int = 10
    patience: int = 5
    lr: float = 1e-4
    weight_decay: float = 1e-4
    tolerance: float = 1e-8
    checkpoint_interval: int = 1000
    sam_rho: float = 0.05

    def __post_init__(self) -> None:
        if self.system not in SYSTEMS:
            raise ValueError(f"Unknown Table 2 baseline system: {self.system}")
        if self.seed not in SEEDS or self.device not in {"cuda", "cpu"}:
            raise ValueError("Unsupported Table 2 seed or device")
        if self.workers < 0 or self.checkpoint_interval < 1 or self.batch_size != 8:
            raise ValueError(
                "Expected nonnegative workers, positive save interval and batch size 8"
            )

    def metadata(self) -> dict:
        return {
            **asdict(self),
            "manifest": PAPER_FILES["manifest.csv"],
            "xlsr_revision": XLSR_REVISION,
            "sam": self.system == CSAM,
            "loss": "weighted_ce",
            "fake_weight": FAKE_WEIGHT,
            "precision": "high",
            "optimizer": "AdamW",
        }


def training_rows(rows: list[Row], split: str, smoke: bool) -> list[Row]:
    if split not in ("train", "dev"):
        raise ValueError("Only train and dev are used to fit detectors")
    selected = [r for r in rows if r.split == split]
    if not smoke:
        return selected
    # Four examples per corpus and label make two full batches.
    tiny = []
    for corpus in ("asvspoof2019_la", "codecfake"):
        for label in (0, 1):
            matches = [r for r in selected if r.label == label and r.path.startswith(corpus + "/")]
            tiny.extend(matches[:4])
    if len(tiny) != 16:
        raise ValueError("Incomplete diagnostic split")
    return tiny


def epoch_batches(rows: list[Row], cfg: Config, epoch: int) -> list[list[int]]:
    if cfg.system == CSAM:
        return list(balanced_batches(rows, cfg.seed, epoch))
    indices = epoch_order(len(rows), cfg.seed, epoch)
    return [
        indices[start : start + cfg.batch_size] for start in range(0, len(rows), cfg.batch_size)
    ]


def _loss(model: Baseline, features: Tensor, last: Tensor, labels: Tensor) -> Tensor:
    loss = weighted_ce(model(features, last), labels)
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite Table 2 baseline loss")
    return loss


def optimize(
    model: Baseline,
    optimizer: torch.optim.Optimizer,
    features: Tensor,
    last: Tensor,
    labels: Tensor,
    cfg: Config,
) -> float:
    """The frozen encoder is deterministic, so both SAM passes share its states."""
    optimizer.zero_grad(set_to_none=True)
    first = _loss(model, features, last, labels)
    first.backward()
    if cfg.system == CSAM:
        with sam_perturbation(model, cfg.sam_rho):
            optimizer.zero_grad(set_to_none=True)
            _loss(model, features, last, labels).backward()
    optimizer.step()
    return float(first.detach())


@dataclass(frozen=True)
class Job:
    cfg: Config
    encoder: AllLayers
    model: Baseline
    optimizer: torch.optim.Optimizer
    directory: Path
    quiet: bool

    def train_epoch(
        self, dataset: Recordings, history: list[dict], start: int, loss_sum: float, count: int
    ) -> float:
        epoch = len(history) + 1
        cfg = self.cfg
        batches = epoch_batches(dataset.rows, cfg, epoch)
        if (
            not 0 <= start <= len(batches)
            or count != sum(map(len, batches[:start]))
            or not np.isfinite(loss_sum)
            or loss_sum < 0
            or (not count and loss_sum != 0.0)
        ):
            raise ValueError("Invalid previous training cursor")
        if start == len(batches):
            return loss_sum / count
        loader = DataLoader(
            dataset,
            batch_sampler=batches[start:],
            num_workers=cfg.workers,
            pin_memory=cfg.device == "cuda",
        )
        # DataLoader draws a worker seed even with zero workers. Recreating it at
        # a partial epoch must not shift CPU dropout or gate-noise draws.
        old_rng = torch.get_rng_state()
        iterator = iter(loader)
        if start:
            torch.set_rng_state(old_rng)
        self.model.train()
        bar = tqdm(
            iterator,
            total=len(batches),
            initial=start,
            desc=f"Train {epoch}",
            mininterval=10,
            disable=self.quiet,
        )
        for step, (wave, labels) in enumerate(bar, start + 1):
            states = self.encoder(wave.to(cfg.device, non_blocking=True))
            view = feature_views(states, (cfg.system,))[cfg.system]
            loss = optimize(
                self.model, self.optimizer, view, states[-1], labels.to(cfg.device), cfg
            )
            loss_sum += loss * len(labels)
            count += len(labels)
            if ((epoch - 1) * len(batches) + step) % cfg.checkpoint_interval == 0:
                save_progress(
                    self.directory,
                    cfg.metadata(),
                    self.model,
                    self.optimizer,
                    history,
                    step,
                    loss_sum,
                    count,
                )
        return loss_sum / count

    @torch.inference_mode()
    def validate(self, loader: DataLoader) -> tuple[float, float]:
        self.model.eval()
        loss_sum = 0.0
        targets, scores = [], []
        for wave, labels in tqdm(loader, desc="Dev", mininterval=10, disable=self.quiet):
            states = self.encoder(wave.to(self.cfg.device, non_blocking=True))
            view = feature_views(states, (self.cfg.system,))[self.cfg.system]
            logits = self.model(view, states[-1])
            loss = weighted_ce(logits, labels.to(self.cfg.device))
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite development loss")
            loss_sum += float(loss) * len(labels)
            targets.append(labels.numpy())
            scores.append(fake_scores(logits))
        labels = np.concatenate(targets)
        _, _, threshold = operating_point(labels, np.concatenate(scores))
        return loss_sum / len(labels), threshold

    def fit(self, train: Recordings, dev: DataLoader, resume: bool) -> None:
        history, start, loss_sum, count = [], 0, 0.0, 0
        cfg = self.cfg
        if resume:
            history, start, loss_sum, count = restore_progress(
                self.directory, cfg.metadata(), self.model, self.optimizer
            )
        else:
            self.directory.mkdir(parents=True, exist_ok=False)
            record_environment(self.directory, cfg.metadata(), cfg.device)
        best = min((r["dev_loss"] for r in history if r["improved"]), default=float("inf"))
        stale = history[-1]["stale"] if history else 0
        while len(history) < cfg.epochs and stale < cfg.patience:
            train_loss = self.train_epoch(train, history, start, loss_sum, count)
            start, loss_sum, count = 0, 0.0, 0
            dev_loss, threshold = self.validate(dev)
            improved = dev_loss < best - cfg.tolerance
            stale = 0 if improved else stale + 1
            if improved:
                best = dev_loss
                pending = self.directory / PENDING
                save_detector(pending, self.model, cfg.seed, threshold, smoke=cfg.smoke)
            record = {
                "epoch": len(history) + 1,
                "train_loss": train_loss,
                "dev_loss": dev_loss,
                "threshold": threshold,
                "improved": improved,
                "stale": stale,
            }
            LOG.info("%s", record)
            history.append(record)
            save_progress(
                self.directory,
                cfg.metadata(),
                self.model,
                self.optimizer,
                history,
                0,
                0.0,
                0,
                improved=improved,
            )
        LOG.info("Selected %s with dev loss %.8g", cfg.system, best)


def run_training(args: argparse.Namespace) -> None:
    cfg = Config(
        args.system,
        args.seed,
        args.device,
        args.workers,
        args.smoke,
        epochs=1 if args.smoke else 10,
    )
    if not args.resume and args.output.exists():
        raise FileExistsError("Choose a new output directory or use --resume")
    if args.resume and not (args.output / "latest.pt").is_file():
        raise FileNotFoundError("Missing latest.pt for --resume")
    seed_process(cfg.seed, "high")
    rows = load_manifest(args.manifest)
    train = Recordings(args.audio, training_rows(rows, "train", cfg.smoke))
    dev = Recordings(args.audio, training_rows(rows, "dev", cfg.smoke))
    validation = DataLoader(
        dev,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.workers,
        pin_memory=cfg.device == "cuda",
    )
    encoder = AllLayers(args.xlsr).to(cfg.device).eval()
    model = Baseline(cfg.system).to(cfg.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    job = Job(cfg, encoder, model, optimizer, args.output, args.quiet)
    job.fit(train, validation, args.resume)
