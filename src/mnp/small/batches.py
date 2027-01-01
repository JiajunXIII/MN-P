"""Small split waveform loading and model-specific input views."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from ..data import Stats, fit_stats, read_audio, standardize
from ..separation import ResidualSeparator
from .splits import SmallInputs, subset


def select_stats(inputs: SmallInputs, smoke: bool) -> Stats | None:
    if inputs.b2 is None:
        return None
    return fit_stats(inputs.b2[subset(inputs.rows, "train", smoke)])


def residual_kind(args: argparse.Namespace, required: bool) -> str:
    kind = "no-vocals" if args.no_vocals else ("demucs" if args.demucs else "none")
    if required and kind == "none":
        raise ValueError("MN-S needs --no-vocals or --demucs")
    if not required and kind != "none":
        raise ValueError("Only MN-S uses --no-vocals or --demucs")
    if args.no_vocals and args.no_vocals.resolve() == args.audio.resolve():
        raise ValueError("Original and no-vocals audio need different directories")
    return kind


@dataclass(frozen=True)
class Batches:
    inputs: SmallInputs
    audio: Path
    device: str
    no_vocals: Path | None
    separator: ResidualSeparator | None

    def read(self, idx: Tensor, need_residual: bool) -> tuple[Tensor, Tensor | None, Tensor]:
        rows = [self.inputs.rows[i] for i in idx.tolist()]
        wave = torch.from_numpy(np.stack([read_audio(self.audio / r.path) for r in rows])).to(
            self.device
        )
        residual = None
        if need_residual:
            if self.separator is not None:
                residual = self.separator(wave)
            elif self.no_vocals:
                raw = np.stack([read_audio(self.no_vocals / r.path) for r in rows])
                residual = torch.from_numpy(raw).to(self.device)
            else:
                raise ValueError("Missing residual source for MN-S")
        labels = torch.tensor([r.label for r in rows], device=self.device, dtype=torch.float32)
        return wave, residual, labels

    def pooled(self, idx: Tensor, stats: Stats | None) -> Tensor | None:
        if stats is None:
            return None
        if self.inputs.b2 is None:
            raise ValueError("Missing raw B2 features")
        values = standardize(self.inputs.b2[idx.numpy()], *stats)
        return torch.from_numpy(values).to(self.device)
