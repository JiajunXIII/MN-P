"""Verify and convert the twelve original Table 2 comparison checkpoints."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import numpy as np
import torch

from mnp.baselines.checkpoint import load_detector, save_detector
from mnp.baselines.models import CSAM, FAD, NES, SLS, Baseline
from mnp.data import SEEDS, sha256

LOG = logging.getLogger(__name__)
# This digest describes the historical manifest before removal of private paths.
ARCHIVE_MANIFEST = "dc8cc310de6a0b613971df4761f5f99531b4d848e52da512635d355be7c23b55"
ROUTES = {
    FAD: ("fad_24", list(range(24))),
    CSAM: ("w2v2_aasist_csam", [5]),
    SLS: ("xlsr_sls_24", list(range(1, 25))),
    NES: ("w2v2_nes2net", [5]),
}
# Verify checkpoint bytes before the restricted loader sees any legacy pickle.
# The second digest binds the exact development threshold to the correct run.
ORIGINAL = {
    ("fad_24", 3407): (
        "9d1b940e76a44f61193a1c3c7a7627ff4364dfb956579e713520f0b0405b0119",
        "81ed7885e99f055c6ac33ae723bff11b6498b3acf1ad1d4ba36bdec06ace77f2",
    ),
    ("w2v2_aasist_csam", 3407): (
        "0acdbc652d31d8b783872d11be6f95662f850fabe7b0ca4a00932580885620a7",
        "13316b89b32ff19c52a69014e72858c33f8625aa805b6c7ed585889fea1a4c15",
    ),
    ("fad_24", 3411): (
        "c56e05a291aa00c2de1277ac263184e45c9c7d67dd7d994c9f5bbedbddd80778",
        "804e8e0f381acf8afa6fe0363defff5d4aebf29d33e0ce054f40a399acd10e90",
    ),
    ("w2v2_aasist_csam", 3411): (
        "223ecedd130cb4bc7ffc480c37f3dff4f8e541e678707140985849652c64d27c",
        "c6a6fe6740119356b882826b594470bd74c66455434ad233f41ba8a630456ba2",
    ),
    ("fad_24", 3417): (
        "41c7a8556f604c61004ea874af87434901499ecd010ae2aaf43a6e3b858d427d",
        "4060a7a95fcf7983af483b75b8087a11aefe1b7e678d582889451509baf7ead9",
    ),
    ("w2v2_aasist_csam", 3417): (
        "f1bbce3e7bc6f22569e0cce984079e523734728c7504aa9aa6c3cad8f0d3069e",
        "01c7ce54ac6489b33e69dc4c088ec2f34ccc5f625fcf1297952ff1a40085854a",
    ),
    ("w2v2_nes2net", 3407): (
        "c811f48bcee89924725f5c2850220c884ad0865baa485aae394ddd6ed3ab7594",
        "0c17b0c8cc360ead98991453d0468fe28ef0745b3fda5455e9d27724e3f44ca6",
    ),
    ("xlsr_sls_24", 3407): (
        "85c6153fbdcb17f737b79b79637a64780b0ae6c29b93b461d2cc8ebfa2456d76",
        "e8a19f85dd3de4c09c16247444b92ad2002eb4d46a8b76a0acaa817228f13a0a",
    ),
    ("w2v2_nes2net", 3411): (
        "22efeb5c7144b10eeef9719871055899d35cef9e31b9a973025936bb9f703c1a",
        "8a0359c1b90080e452eafeedbb9fc7b9b09515f2e246257154c531420809786b",
    ),
    ("xlsr_sls_24", 3411): (
        "d810aa8477a900b2a86af24de347ad197f236842d9224c368258b89ed33a43fb",
        "91d0a79081faad6111d2e125d4b2ea4355f29128c73e8a0f39646d316e44660c",
    ),
    ("w2v2_nes2net", 3417): (
        "ff7d557ef1a310059b5d62d27ea14dd1505f0d08783bfd3c2de8ab42855c7026",
        "433b969ef45c02eb8be5f7c29359a3b4532b9e0f2d80d895bb8b3960d75efc69",
    ),
    ("xlsr_sls_24", 3417): (
        "491e6bb721f278ea195257fe2ba4dd491d38aae69a356adb634d594388c3fd34",
        "bfa9b994a2f2c5430355ee376cbfb0c763063e6279b4afc0d99e72c864c03399",
    ),
}


def convert(root: Path, output: Path, system: str, seed: int) -> Path:
    arm, indices = ROUTES[system]
    folder = root / "supplemental_v1" if system in (SLS, NES) else root
    folder = folder / "formal" / f"seed{seed}" / arm
    checkpoint = folder / "best_model.pt"
    dev = folder / "dev_metrics.json"
    if (sha256(checkpoint), sha256(dev)) != ORIGINAL[arm, seed]:
        raise ValueError(f"Unexpected original checkpoint or threshold for {system} {seed}")
    metrics = json.loads(dev.read_text(encoding="utf8"))
    audit = json.loads((folder / "model_audit.json").read_text(encoding="utf8"))
    if (
        not audit["passed"]
        or audit["arm"] != arm
        or audit["source_indexes"] != indices
        or audit["frozen_ssl_trainable_parameters"] != 0
        or audit["weighted_loss"] != "weighted_ce"
        or audit["physical_batch_size"] != 8
    ):
        raise ValueError("Original layer selection audit mismatch")
    # NumPy RNG arrays in the trusted original training state need a narrow allowlist.
    allowed = [np.core.multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype(np.uint32))]
    with torch.serialization.safe_globals(allowed):
        original = torch.load(checkpoint, map_location="cpu", weights_only=True)
    identity = original["contract"]
    if (
        identity["run_name"] != arm
        or identity["seed"] != seed
        or identity["manifest_sha256"] != ARCHIVE_MANIFEST
        or original["progress"]["best_epoch"] != metrics["best_epoch"]
    ):
        raise ValueError("Baseline run or checkpoint epoch mismatch")
    model = Baseline(system)
    if sum(p.numel() for p in model.parameters()) != audit["trainable_parameters"]:
        raise ValueError("Unexpected number of trainable detector parameters")
    state = original["model_non_ssl_state"]
    model.load_state_dict(state, strict=True)
    threshold = float(metrics["dev_eer_threshold"])
    target = output / f"{system}-{seed}.safetensors"
    if target.exists():
        raise FileExistsError(target)
    save_detector(target, model, seed, threshold, smoke=False)
    restored = load_detector(target)
    if (restored.model.system, restored.seed, restored.threshold) != (system, seed, threshold):
        raise ValueError("Detector metadata changed during conversion")
    values = restored.model.state_dict()
    if any(v.dtype != values[k].dtype or not torch.equal(v, values[k]) for k, v in state.items()):
        raise ValueError("Detector weights changed during conversion")
    LOG.info("Verified %s (%d tensors)", target.name, len(values))
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs", type=Path, required=True, help="Root of the main and supplemental baseline runs"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    root = args.runs.resolve()
    if os.name == "nt" and not str(root).startswith("\\\\?\\"):
        value = str(root)
        root = Path("\\\\?\\UNC\\" + value[2:] if value.startswith("\\\\") else "\\\\?\\" + value)
    args.output.mkdir(parents=True, exist_ok=False)
    files = [convert(root, args.output, system, seed) for system in ROUTES for seed in SEEDS]
    digest = "".join(f"{sha256(p)}  {p.name}\n" for p in sorted(files))
    (args.output / "SHA256SUMS.txt").write_text(digest, encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
