"""Convert the original three MN-S checkpoints and their held-out row manifests."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import os
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load, save

from mnp.ablation import MANIFEST_HASH, MODEL_HASH, SequenceHead
from mnp.data import SEEDS, sha256
from mnp.weights import XLSR_REVISION

LOG = logging.getLogger(__name__)
ARM = "xlsr_sequence_moef_b2_no_vocals_sequence_crossview_gate_aasist"
SOURCE_HASHES = {
    3407: (
        "1b3b8f152a059ca0c260d3122e0ccaaeaf96b3def8b3230cfbf4de0116f6c400",
        "397264eea00550e148f5b829b71b17c7096a8c60b46bfec45221d918334b23e7",
        "c62b8efc2f7794bf197176d8f6fb9c14ebbb16001014ef7b890509d445009036",
    ),
    3411: (
        "00e4c89559bc4688bc63590ab6512f6a6305ef8e5ce1c9be705dde7b0495131f",
        "0e805f5a35d9444a6532b738a339c8e92ee4097b4b92e885015d72d96ec37b80",
        "386304cf56c554f82515137cec631ea3781447766f1bc1f53c090afc6685c08a",
    ),
    3417: (
        "e95165ec28bb6d9792e7078420c0bc3742c9023f070e7dcefc03f8209cc0eb02",
        "dfc10c014a248f8f0f34a9866264e8f2d5c4d42e2408ce3f3c6c646a45971bc8",
        "c56026f9809a7c82cf4c35a124451772f38bcb456953a44769e5a0875f102c55",
    ),
}


def manifest_bytes(source: Path, seed: int, split_hash: str) -> bytes:
    ids = []
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["id", "path", "split", "label", "bucket"])
    with source.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            idx = int(row["runtime_row_idx"])
            ids.append(idx)
            corpus, subset, stem = row["sample_id"].split("::")
            prefix = f"{corpus}/test" if corpus == "codecfake" else corpus
            writer.writerow(
                [
                    idx,
                    f"{prefix}/{subset}/{stem}.wav",
                    row["split"],
                    row["label_binary"],
                    row["bucket"],
                ]
            )
    fingerprint = hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()
    data = buffer.getvalue().encode("utf-8")
    if fingerprint != split_hash or hashlib.sha256(data).hexdigest() != MANIFEST_HASH[seed]:
        raise ValueError(f"Invalid MN-S test split for {seed}")
    return data


def convert(run: Path, seed: int) -> tuple[bytes, bytes]:
    checkpoint, predictions, metrics = (
        run / name for name in ("best_model.pt", "test_predictions.csv", "dev_metrics.json")
    )
    if tuple(map(sha256, (checkpoint, predictions, metrics))) != SOURCE_HASHES[seed]:
        raise ValueError(f"Original artifact SHA-256 mismatch for {seed}")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = saved["train_config"]
    if (
        saved["run_name"] != ARM
        or cfg["seed"] != seed
        or cfg["sequence_protocol"] != "b_main_mixed_train_full_candidate"
        or saved["frozen_ssl_in_checkpoint"]
        or cfg["batch_size"] != 4
    ):
        raise ValueError("Unexpected MN-S run configuration")
    manifest = manifest_bytes(predictions, seed, saved["split_fingerprints"]["test"]["sha256"])
    threshold = json.loads(metrics.read_text(encoding="utf-8"))["dev_eer_threshold"]
    info = {
        "format": "mn-s-v1",
        "seed": seed,
        "threshold": threshold,
        "manifest": MANIFEST_HASH[seed],
        "xlsr_revision": XLSR_REVISION,
    }
    head = SequenceHead()
    state = saved["model_non_ssl_state"]
    head.load_state_dict(state, strict=True)
    tensors = head.state_dict()
    if any(not torch.isfinite(v).all() for v in tensors.values()):
        raise ValueError("Invalid MN-S state")
    weights = save(
        tensors, metadata={"provenance": json.dumps(info, sort_keys=True, separators=(",", ":"))}
    )
    restored = load(weights)
    if any(
        restored[k].dtype != v.dtype or not torch.equal(restored[k], v) for k, v in state.items()
    ):
        raise ValueError("MN-S tensors changed during conversion")
    if hashlib.sha256(weights).hexdigest() != MODEL_HASH[seed]:
        raise ValueError("MN-S encoding differs from the release. Use safetensors 0.8.0.")
    return manifest, weights


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--formal", type=Path, required=True, help="Directory holding the three mixed-training runs"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.formal.resolve()
    if os.name == "nt" and not str(root).startswith("\\\\?\\"):
        root = Path("\\\\?\\" + str(root))
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args.output.mkdir(parents=True, exist_ok=False)
    for seed in SEEDS:
        run = root / f"b_main_mixed_train_seed{seed}_no_csam" / ARM
        manifest, weights = convert(run, seed)
        for name, data in ((f"test-{seed}.csv", manifest), (f"mn-s-{seed}.safetensors", weights)):
            with (args.output / name).open("xb") as out:
                out.write(data)
            LOG.info("%s  %s", sha256(args.output / name), name)


if __name__ == "__main__":
    main()
