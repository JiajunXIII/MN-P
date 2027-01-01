"""Convert trusted linear heads into one path-independent Table 1 package."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save
from torch import Tensor

from mnp.data import CU, sha256
from mnp.screening import (
    BATCH,
    CLASSES,
    FORMAT,
    SPACES,
    TOTAL_ROWS,
    Probe,
    TestSet,
    closed_class,
    feature_path,
    validate_probe,
)

LOG = logging.getLogger(__name__)
INDEX_SHA256 = "590755af3f4b94e558fdd175457da5444817c5f7274272c68826e0cef09734b6"


def absolute(path: Path) -> Path:
    """Preserve the original long experiment names on Windows."""
    value = os.path.abspath(path)
    if os.name != "nt" or value.startswith("\\\\?\\"):
        return Path(value)
    if value.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + value[2:])
    return Path("\\\\?\\" + value)


def read_test(index: Path) -> TestSet:
    if sha256(index) != INDEX_SHA256:
        raise ValueError("Expected the original speech-only screening runtime_index")
    positions, labels, cu, sources = [], [], [], []
    with index.open(encoding="utf-8-sig", newline="") as handle:
        for row_id, row in enumerate(csv.DictReader(handle)):
            if int(row["runtime_row_idx"]) != row_id:
                raise ValueError("Unaligned runtime_index")
            if row["split"] != "test":
                continue
            positions.append(row_id)
            labels.append(int(row["label_binary"]))
            cu.append(row["bucket"] == CU)
            sources.append(closed_class(row["source_label"]))
    test = TestSet(
        rows=np.array(positions, dtype=np.int32),
        label=np.array(labels, dtype=np.int8),
        cu=np.array(cu, dtype=bool),
        source=np.array(sources, dtype=np.int8),
    )
    test.validate()
    return test


def head(path: Path) -> tuple[Tensor, Tensor]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    state = payload["state_dict"]
    if set(state) != {"proj.weight", "proj.bias"}:
        raise ValueError(f"Unexpected linear state in {path.name}")
    return state["proj.weight"], state["proj.bias"]


def load_probe(run: Path, dim: int) -> Probe:
    config = json.loads((run / "run_config_v2.json").read_text(encoding="utf-8"))
    classes = run / "probe_class_maps/source_id_fake_probe.json"
    if json.loads(classes.read_text(encoding="utf-8")) != dict(zip(CLASSES, range(12))):
        raise ValueError(f"Wrong source class map for {run.name}")
    if (
        config["space_name"] != run.name
        or config["feature_layout"]["feature_dim"] != dim
        or config["probe_profile"] != "asv_seen_equiv_v2_2"
        or config["seed"] != 3407
        or config["model"]["batch_size"] != BATCH
        or config["model"]["model_type"] != "linear"
    ):
        raise ValueError(f"Unexpected screening settings for {run.name}")
    models = run / "models"
    with np.load(models / "preprocessor_stats.npz", allow_pickle=False) as stats:
        probe = Probe(
            torch.from_numpy(stats["fill_values"]),
            torch.from_numpy(stats["mean"]),
            torch.from_numpy(stats["std"]),
            *head(models / "binary_head.pt"),
            *head(models / "probe_source_id_fake_probe.pt"),
        )
    validate_probe(probe, dim)
    return probe


def pack(index: Path, runs: Path, features: Path, output: Path, device: torch.device) -> None:
    """Check all 36 archived metrics before publishing any tensors."""
    if output.exists():
        raise FileExistsError(f"Choose a new output file: {output}")
    test = read_test(index)
    tensors = {f"test.{f.name}": torch.from_numpy(getattr(test, f.name)) for f in fields(TestSet)}
    ranking = runs / "space_ranking_v2_2_equal_internal_mean.csv"
    with ranking.open(encoding="utf-8-sig", newline="") as handle:
        reference = {row["space_name"]: row for row in csv.DictReader(handle)}
    if set(reference) != {name for _, name, _ in SPACES}:
        raise ValueError("Original ranking must cover all 12 spaces")
    keys = ("test_eer", "eer_codec_unseen_eval", "source_id_fake_probe_macro_f1_closed_set")
    digests = {}
    for code, name, dim in SPACES:
        path = feature_path(features, name)
        feature = np.load(path, mmap_mode="r", allow_pickle=False)
        if feature.shape != (TOTAL_ROWS, dim) or feature.dtype != np.float32:
            raise ValueError(f"Unexpected matrix for {name}")
        probe = load_probe(runs / name, dim)
        actual = probe.evaluate(feature, test, device)
        expected = [float(reference[name][key]) for key in keys]
        # A CPU GEMM can move B6 scores across a single ROC step.
        tolerance = 2e-5 if device.type == "cpu" else 1e-10
        np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=0, err_msg=name)
        LOG.info(
            "%s max absolute difference %.3g", code, np.max(np.abs(np.subtract(actual, expected)))
        )
        digests[name] = sha256(path)
        for f in fields(Probe):
            tensors[f"{name}.{f.name}"] = getattr(probe, f.name).contiguous()
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = save(tensors, metadata={FORMAT: json.dumps(digests, sort_keys=True)})
    with output.open("xb") as handle:
        handle.write(payload)
    LOG.info("Wrote %s (%d bytes), sha256=%s", output.name, len(payload), sha256(output))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-index", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.set_float32_matmul_precision("highest")
    pack(
        absolute(args.runtime_index),
        absolute(args.runs),
        absolute(args.features),
        absolute(args.output),
        torch.device(args.device),
    )


if __name__ == "__main__":
    main()
