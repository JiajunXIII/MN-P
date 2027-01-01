"""Generate a local MN-P feature cache from the fixed WAV tree and pinned HTDemucs."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .data import PAPER_FILES, Row, check_b2, check_paper_split, read_audio, read_rows, sha256
from .residual import extract_b2
from .separation import ResidualSeparator

LOG = logging.getLogger(__name__)


def _record(path: Path, values: dict) -> None:
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def process_batches(
    rows: list[Row],
    audio: Path,
    output: Path,
    separator: ResidualSeparator,
    device: str,
    batch_size: int,
    resume: bool,
) -> None:
    """Commit complete batches to a memory map. Incomplete runs cannot pass Inputs.load."""
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    file = output / "b2.npy"
    progress = output / "progress.json"
    manifest_hash = sha256(output / "manifest.csv")
    info = {
        "manifest.csv": manifest_hash,
        "rows": len(rows),
        "batch_size": batch_size,
        "torch": str(torch.__version__),
        "device": device,
    }
    if (output / "inputs.json").exists():
        raise FileExistsError("The output cache is complete. Use a new folder.")
    digest = hashlib.sha256()
    if resume:
        state = json.loads(progress.read_text(encoding="utf-8"))
        start = int(state.pop("next"))
        prefix = state.pop("prefix_sha256", None)
        if (
            state != info
            or not 0 <= start <= len(rows)
            or (start != len(rows) and start % batch_size)
        ):
            raise ValueError("Incompatible extraction settings or manifest")
        matrix = np.load(file, mmap_mode="r+", allow_pickle=False)
        if matrix.shape != (len(rows), 127) or matrix.dtype != np.float32:
            raise ValueError("Invalid partial matrix")
        digest.update(matrix[:start])
        if digest.hexdigest() != prefix:
            raise ValueError("Completed B2 rows changed since the previous batch")
    else:
        if file.exists() or progress.exists():
            raise FileExistsError("Existing cache. Resume or use a new folder.")
        start = 0
        matrix = np.lib.format.open_memmap(
            file, mode="w+", dtype=np.float32, shape=(len(rows), 127)
        )
        _record(progress, dict(info, next=0, prefix_sha256=digest.hexdigest()))
    for offset in tqdm(range(start, len(rows), batch_size), desc="HTDemucs + B2", mininterval=10):
        part = rows[offset : offset + batch_size]
        waves = np.stack([read_audio(audio / row.path) for row in part])
        with torch.no_grad():
            no_vocals = separator(torch.from_numpy(waves).to(device))
            features = extract_b2(no_vocals).cpu().numpy()
        check_b2(features)
        if len(features) != len(part):
            raise ValueError("Residual count differs from the waveform batch")
        end = offset + len(part)
        matrix[offset:end] = features
        matrix.flush()
        digest.update(matrix[offset:end])
        _record(progress, dict(info, next=end, prefix_sha256=digest.hexdigest()))
    check_b2(matrix)
    _record(output / "inputs.json", {**info, "source": "recomputed", "b2.npy": sha256(file)})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "audio", "demucs", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if sha256(args.manifest) != PAPER_FILES["manifest.csv"]:
        parser.error("Expected the original portable manifest.csv")
    rows = read_rows(args.manifest)
    check_paper_split(rows)
    if args.resume:
        if sha256(args.output / "manifest.csv") != PAPER_FILES["manifest.csv"]:
            parser.error("Manifest in output folder changed")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(args.manifest, args.output / "manifest.csv")
    separator = ResidualSeparator(args.demucs)
    process_batches(
        rows, args.audio, args.output, separator, args.device, args.batch_size, args.resume
    )
    LOG.warning("Use --recomputed with mnp.train or mnp.evaluate for this cache.")


if __name__ == "__main__":
    main()
