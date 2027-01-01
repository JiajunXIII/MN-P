"""Check the required local files and evaluate archived MN-P checkpoints offline."""

from __future__ import annotations

import argparse
import csv
import hashlib
import logging
import os
import re
import subprocess
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path, PurePosixPath

LOG = logging.getLogger(__name__)
SOURCE = Path(__file__).resolve().parents[1]
TASKS = ("mn-p-aasist", "table1", "table2", "table3-mns", "all")
# Pinned here as well to allow preflight before installing any ML packages.
# tests/test_checkpoint_entry.py checks these against the source modules.
SEEDS = (3407, 3411, 3417)
MAIN_SYSTEMS = ("mn-p-aasist", "m0-aasist", "mn-p-nes2net", "m0-nes2net")
BASELINE_SYSTEMS = ("fad", "w2v2-aasist-csam", "xls-r-sls", "w2v2-nes2net")
XLSR_HASHES = {
    "config.json": "0bffa0d0e98153e883b828d86491f3c6062cb563dc9d7a9cfd1790da30c286ac",
    "pytorch_model.bin": "d5e490574712ad0a6736923b9ed11d4cd51c78609c36205f704fc4e87b11d2e0",
}


def _safe_name(name: str) -> None:
    path = PurePosixPath(name)
    if (
        not path.parts
        or path.is_absolute()
        or ".." in path.parts
        or str(path) != name
        or any(c in name for c in ("\\", ":", "\x00"))
        or any(part.endswith((" ", ".")) for part in path.parts)
    ):
        raise ValueError(f"Unsafe relative path: {name!r}")


def _catalog(filename: str) -> dict[str, str]:
    result = {}
    path = SOURCE / "protocol" / filename
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        digest, name = line.split("  ", 1)
        _safe_name(name)
        if name in result or not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise ValueError(f"Invalid SHA-256 record in {path}")
        result[name] = digest
    return result


def _heads(task: str, baselines: bool = False) -> list[str]:
    if baselines:
        systems = BASELINE_SYSTEMS
    else:
        systems = ("mn-p-aasist",) if task == "mn-p-aasist" else MAIN_SYSTEMS
    folder = "baselines" if baselines else "weights"
    return [f"{folder}/{s}-{seed}.safetensors" for s in systems for seed in SEEDS]


def expected_files(task: str) -> dict[str, str]:
    """Use trusted source manifests, never a checksum list from the data directory."""
    if task not in TASKS:
        raise ValueError(f"Unknown task: {task}")
    assets = _catalog("assets.sha256")
    names = []
    result = {}
    if task in ("table1", "all"):
        names.append("screening/screening.safetensors")
        matrices = _catalog("matrices.sha256")
        if len(matrices) != 12 or any(not n.endswith(".npy") or "/" in n for n in matrices):
            raise ValueError("Expected the twelve original matrix filenames")
        result.update({f"data/features/{name}": digest for name, digest in matrices.items()})
    if task in ("mn-p-aasist", "table2", "all"):
        names.extend(("inputs/manifest.csv", "inputs/b2.npy", "inputs/inputs.json"))
        names.extend(_heads(task))
    if task in ("table2", "all"):
        assets.update(_catalog("training-assets.sha256"))
        names.extend(_heads(task, baselines=True))
    if task in ("table3-mns", "all"):
        names.extend(f"ablation/mn-s-{s}.safetensors" for s in SEEDS)
        names.extend(f"ablation/test-{s}.csv" for s in SEEDS)
    for name in names:
        if name not in assets:
            raise ValueError(f"Missing protocol checksum for {name}")
        result["assets/" + name] = assets[name]
    return result


def _local_file(root: Path, name: str) -> Path:
    _safe_name(name)
    file = root / name
    if not file.resolve().is_relative_to(root):
        raise ValueError(f"Link outside the selected directory: {file}")
    if not file.is_file():
        raise FileNotFoundError(f"Missing input: {file}")
    return file


def _verify_hashes(root: Path, records: dict[str, str]) -> None:
    for name, expected in records.items():
        path = _local_file(root, name)
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch: {path}")


def _check_feature_layout(root: Path, records: dict[str, str]) -> None:
    """Mirror the screening reader's ambiguity check before dispatching any commands."""
    features = root / "data/features"
    for name in records:
        if not name.startswith("data/features/"):
            continue
        flat = root / name
        nested = Path(flat.stem) / flat.name
        others = [features / nested, *features.glob(f"features_*/{nested.as_posix()}")]
        if any(path.is_file() for path in others):
            raise ValueError(f"Multiple matches for {flat.name} in {features}")


def _test_paths(manifest: Path, *, test_only: bool = False) -> set[str]:
    paths: set[str] = set()
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["id", "path", "split", "label", "bucket"]:
            raise ValueError(f"Unexpected CSV header: {manifest}")
        for row in reader:
            if row["split"] in ("train", "dev") and not test_only:
                continue
            name = row["path"] or ""
            _safe_name(name)
            if row["split"] != "test" or not name.endswith(".wav") or name in paths:
                raise ValueError(f"Invalid test record in {manifest} at line {reader.line_num}")
            paths.add(name)
    if not paths:
        raise ValueError(f"Empty test roster: {manifest}")
    return paths


def preflight(task: str, root: Path, xlsr: Path) -> None:
    """Verify the full dependency set before any output, model load or child process."""
    records = expected_files(task)
    _verify_hashes(root, records)
    if task in ("table1", "all"):
        _check_feature_layout(root, records)
    n_hashes = len(records)
    if task != "table1":
        _verify_hashes(xlsr, XLSR_HASHES)
        n_hashes += len(XLSR_HASHES)

    originals: set[str] = set()
    residuals: set[str] = set()
    if task in ("mn-p-aasist", "table2", "all"):
        originals.update(_test_paths(root / "assets/inputs/manifest.csv"))
    if task in ("table3-mns", "all"):
        if (root / "data/fixed_4s_16k").resolve() == (root / "data/no_vocals").resolve():
            raise ValueError("Use separate directories for original and no-vocals WAVs")
        for seed in SEEDS:
            path = root / f"assets/ablation/test-{seed}.csv"
            residuals.update(_test_paths(path, test_only=True))
        originals.update(residuals)
    for subdir, names in (("fixed_4s_16k", originals), ("no_vocals", residuals)):
        if not names:
            continue
        base = (root / "data" / subdir).resolve()
        if not base.is_relative_to(root):
            raise ValueError(f"Audio root outside --root: {base}")
        for name in sorted(names):
            _local_file(base, name)
    LOG.info(
        "Verified %d file hashes and found %d original / %d residual WAV paths. "
        "Audio contents were not checked.",
        n_hashes,
        len(originals),
        len(residuals),
    )


def commands(
    task: str, root: Path, xlsr: Path, device: str, output: Path
) -> Iterator[tuple[str | Path, ...]]:
    """Dispatch only the public fixed-weight evaluators and compatible report collector."""
    assets = root / "assets"
    data = root / "data"
    common = ("--audio", data / "fixed_4s_16k", "--xlsr", xlsr, "--device", device)
    if task in ("table1", "all"):
        yield (
            "mnp.screening",
            "--features",
            data / "features",
            "--bundle",
            assets / "screening/screening.safetensors",
            "--device",
            device,
            "--output",
            output / "table1",
        )
    if task in ("mn-p-aasist", "table2", "all"):
        yield (
            "mnp.evaluate",
            "--inputs",
            assets / "inputs",
            *common,
            "--weights",
            *(assets / name for name in _heads(task)),
            "--output",
            output / "main",
        )
    if task in ("table2", "all"):
        yield (
            "mnp.baselines",
            "evaluate",
            "--manifest",
            assets / "inputs/manifest.csv",
            *common,
            "--weights",
            *(assets / name for name in _heads(task, baselines=True)),
            "--output",
            output / "baselines",
        )
    if task in ("table3-mns", "all"):
        yield (
            "mnp.ablation",
            "--bundle",
            assets / "ablation",
            *common,
            "--no-vocals",
            data / "no_vocals",
            "--output",
            output / "mn-s.json",
        )
    if task in ("table2", "all"):
        screening = ("--table1", output / "table1/table1.csv") if task == "all" else ()
        yield (
            "mnp.collect",
            *screening,
            "--table2",
            output / "main/metrics.json",
            output / "baselines/metrics.json",
            "--output",
            output / "tables",
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument(
        "--root", type=Path, default=Path("."), help="Parent of assets/, data/, models/"
    )
    parser.add_argument("--xlsr", type=Path, help="External XLS-R folder, default ROOT/models/xlsr")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, help="New results directory")
    parser.add_argument(
        "--check-only", action="store_true", help="Read-only hash and WAV path check"
    )
    args = parser.parse_args(argv)
    if not args.check_only and args.output is None:
        parser.error("Supply a new --output directory or use --check-only")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        root = args.root.resolve(strict=True)
        xlsr = args.xlsr or root / "models/xlsr"
        if args.task != "table1":
            xlsr = xlsr.resolve()
            if not args.xlsr and not xlsr.is_relative_to(root):
                raise ValueError("Use --xlsr explicitly to select an encoder outside --root")
        if args.output and (args.output.exists() or args.output.is_symlink()):
            raise FileExistsError(f"Choose a new output directory: {args.output}")
        preflight(args.task, root, xlsr)
        if args.check_only:
            LOG.info("Read-only check complete. No models or commands were started.")
            return 0
        output = args.output.absolute()
        output.mkdir(parents=True, exist_ok=False)
        # Use this source release even when an older wheel is installed.
        env = dict(
            os.environ,
            PYTHONPATH=str(SOURCE / "src"),
            HF_HUB_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
        )
        for command in commands(args.task, root, xlsr, args.device, output):
            LOG.info("Running %s", command[0])
            subprocess.run(
                [sys.executable, "-B", "-X", "utf8", "-m", *map(str, command)],
                cwd=SOURCE / "src",
                env=env,
                check=True,
            )
        LOG.info("Results in %s", output)
        return 0
    except subprocess.CalledProcessError as exc:
        LOG.error("Evaluation stopped after a command failed (exit %d)", exc.returncode)
        return 1
    except (OSError, RuntimeError, ValueError, csv.Error) as exc:
        LOG.error("%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
