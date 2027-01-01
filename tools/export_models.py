"""Convert the authors' trusted archival runs to the public, path-independent format."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
from pathlib import Path

import numpy as np
import torch

from mnp.data import SEEDS, Inputs, Stats, fit_stats, sha256
from mnp.model import SYSTEMS, Head
from mnp.weights import load_head, save_head

STAGE = Path("experiments/stage5_version_b_sequence_moef")
ORIGINAL = "version_b_full_final_label_matched_50758_no_csam_weighted"
COMPARISON = "baseline_comparison_full_final_3seed_50758"
ROUTES = {
    "mn-p-aasist": "xlsr_sequence_moef_b2_crossview_gate_aasist",
    "m0-aasist": "xlsr_sequence_moef_mixed_binary_aasist",
    "mn-p-nes2net": "mn_p_10_nes2net",
    "m0-nes2net": "m0_10_nes2net",
}
HASHES = {
    "manifest_sha256": "dc8cc310de6a0b613971df4761f5f99531b4d848e52da512635d355be7c23b55",
    "b2_feature_sha256": "44bdc7eea436e2d75bf3565d0a3214d11b2fc4fa1f1019e5edc40246d3375615",
    "runtime_index_sha256": "590755af3f4b94e558fdd175457da5444817c5f7274272c68826e0cef09734b6",
}
LOG = logging.getLogger(__name__)


def absolute(path: str) -> Path:
    root = str(Path(path).resolve())
    if os.name == "nt" and not root.startswith("\\\\?\\"):
        return Path("\\\\?\\" + root)
    return Path(root)


def pack_inputs(archive: Path, directory: Path) -> Inputs:
    manifest = archive / STAGE / ORIGINAL / "manifest/full_final_manifest.csv"
    b2_name = "b2_demucs_no_vocals_fp_normal"
    features = archive / "data/processed/features_v2_2_enfix" / b2_name / f"{b2_name}.npy"
    index = archive / "metadata/phase2_v2_2_enfix/phase2_runtime_index_v2_2_enfix_normal.csv"
    for path, key in (
        (manifest, "manifest_sha256"),
        (features, "b2_feature_sha256"),
        (index, "runtime_index_sha256"),
    ):
        if sha256(path) != HASHES[key]:
            raise ValueError(f"Original input failed verification: {path.name}")
    directory.mkdir(exist_ok=True, parents=True)
    ids = []
    with (
        manifest.open(encoding="utf-8-sig", newline="") as src,
        (directory / "manifest.csv").open("x", encoding="utf-8", newline="") as out,
    ):
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["id", "path", "split", "label", "bucket"])
        for row in csv.DictReader(src):
            split = row["split_role"]
            if split == "test_full_pool":
                if row["in_primary_test"] != "True":
                    continue
                split = "test"
            idx = int(row["runtime_row_idx"])
            relative = row["wav_path"].split("/fixed_4s_16k/")[1]
            writer.writerow([idx, relative, split, row["label_binary"], row["bucket"]])
            ids.append(idx)
    matrix = np.load(features, mmap_mode="r", allow_pickle=False)
    with (directory / "b2.npy").open("xb") as out:
        np.save(out, matrix[ids], allow_pickle=False)
    hashes = {file: sha256(directory / file) for file in ("manifest.csv", "b2.npy")}
    (directory / "inputs.json").write_text(
        json.dumps(hashes, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return Inputs.load(directory)


def original_run(archive: Path, runs: Path, system: str, seed: int) -> tuple[Path, str]:
    compare = runs / STAGE / COMPARISON
    if system.endswith("-aasist"):
        root = archive if seed == 3407 else runs
        tag = "pilot" if seed == 3407 else "full"
        folder = root / STAGE / f"{ORIGINAL}_optimized_v2" / f"{tag}_seed{seed}" / ROUTES[system]
        short = "mn_p_10" if system.startswith("mn-p-") else "m0_10"
        audit = compare / "imported_existing" / f"seed{seed}" / short / "import_audit.json"
        expected = json.loads(audit.read_text(encoding="utf-8"))["best_model"]["sha256"]
    else:
        folder = compare / "ablation_v1/formal" / f"seed{seed}" / ROUTES[system]
        audit = folder / "checkpoint_audit.json"
        expected = json.loads(audit.read_text(encoding="utf-8"))["best_model_sha256"]
    return folder, expected


def export(folder: Path, digest: str, dest: Path, system: str, seed: int, stats: Stats) -> None:
    source = folder / "best_model.pt"
    if sha256(source) != digest:
        raise ValueError(f"Checkpoint failed its original SHA-256 audit: {system} {seed}")
    # The legacy RNG record uses NumPy uint32. Only use this converter on trusted runs.
    allowed = [np.core.multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype(np.uint32))]
    with torch.serialization.safe_globals(allowed):
        old = torch.load(source, map_location="cpu", weights_only=True)
    contract = old["contract"]
    for key, value in {"run_name": ROUTES[system], "seed": seed, **HASHES}.items():
        if contract.get(key) != value:
            raise ValueError(f"Mismatched {key} in {system} {seed}")
    head = Head(system)
    head.load_state_dict(old["model_non_ssl_state"], strict=True)
    metrics = json.loads((folder / "dev_metrics.json").read_text(encoding="utf-8"))
    threshold = float(metrics["dev_eer_threshold"])
    target = dest / f"{system}-{seed}.safetensors"
    if target.exists():
        raise FileExistsError(target)
    save_head(target, head, seed, threshold, stats)
    loaded = load_head(target)
    state = loaded.head.state_dict()
    if loaded.seed != seed or loaded.threshold != threshold or loaded.head.name != system:
        raise ValueError("Metadata round trip failed")
    if any(not torch.equal(v, state[k]) for k, v in old["model_non_ssl_state"].items()):
        raise ValueError("Weights changed in conversion")
    LOG.info("%s  %s  %d tensors", target.name, sha256(target), len(state))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=absolute, required=True)
    parser.add_argument("--runs-root", type=absolute, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reuse-inputs", action="store_true")
    parser.add_argument("--systems", nargs="+", choices=SYSTEMS, default=SYSTEMS)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    directory = args.output / "inputs"
    inputs = (
        Inputs.load(directory) if args.reuse_inputs else pack_inputs(args.archive_root, directory)
    )
    stats = fit_stats(inputs.b2[inputs.select("train")])
    for system in args.systems:
        for seed in SEEDS:
            folder, digest = original_run(args.archive_root, args.runs_root, system, seed)
            export(folder, digest, args.output / "weights", system, seed, stats)


if __name__ == "__main__":
    main()
