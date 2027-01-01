"""Environment and reproducibility settings for local training runs."""

from __future__ import annotations

import json
import logging
import os
import platform
import random
import subprocess
import sys
from importlib.metadata import distributions
from pathlib import Path

import numpy as np
import torch

LOG = logging.getLogger(__name__)


def seed_process(seed: int, precision: str = "highest") -> None:
    if os.environ.get("PYTHONHASHSEED") != str(seed):
        LOG.warning("Set PYTHONHASHSEED=%d before starting Python for a fixed hash seed", seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision(precision)


def record_environment(directory: Path, config: dict, device: str) -> None:
    """Keep run configuration, hardware and dependency versions alongside the weights."""
    facts = {
        "config": config,
        "python": platform.python_version(),
        "platform": platform.system(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "cuda": torch.version.cuda,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if str(device).startswith("cuda") else None,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "matmul_precision": torch.get_float32_matmul_precision(),
    }
    LOG.info("Run settings %s", json.dumps(facts, sort_keys=True))
    (directory / "run.json").write_text(
        json.dumps(facts, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    result = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"],
        capture_output=True,
        check=False,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    # Never keep local paths, index credentials or direct URLs in the inventory.
    lines = sorted(
        line for line in result.stdout.splitlines() if "==" in line and "://" not in line
    )
    if result.returncode or not lines:
        lines = sorted(f"{p.metadata['Name']}=={p.version}" for p in distributions())
    (directory / "pip_freeze.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
