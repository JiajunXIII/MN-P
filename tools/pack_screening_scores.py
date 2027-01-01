"""Export score-only Table 1 evidence with no filenames, row IDs or source predictions."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import secrets
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch
from pack_screening import absolute
from safetensors import safe_open

from mnp.data import CU
from mnp.screen_replay import calculate
from mnp.screening import (
    FORMAT,
    SPACES,
    Probe,
    TestSet,
    feature_path,
    open_features,
    validate_probe,
)

LOG = logging.getLogger(__name__)


def binary_scores(path: Path, test: TestSet) -> np.ndarray:
    values = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for i, row in enumerate(csv.DictReader(stream)):
            if (
                i >= len(test.rows)
                or int(row["runtime_row_idx"]) != test.rows[i]
                or int(row["label_binary"]) != test.label[i]
                or (row["bucket"] == CU) != test.cu[i]
            ):
                raise ValueError(f"Archived score rows do not align with the frozen split at {i}")
            values.append(float(row["spoof_score"]))
    if len(values) != len(test.rows):
        raise ValueError("Incomplete screening scores")
    return np.array(values, dtype=np.float32)


def pack(args: argparse.Namespace) -> None:
    with (args.runs / "space_ranking_v2_2_equal_internal_mean.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        refs = {row["space_name"]: row for row in csv.DictReader(stream)}
    with safe_open(str(args.bundle), framework="pt", device="cpu") as data:
        hashes = json.loads(data.metadata()[FORMAT])
        test = TestSet(
            **{f.name: data.get_tensor(f"test.{f.name}").numpy() for f in fields(TestSet)}
        )
        test.validate()
        order = np.random.default_rng(secrets.randbits(128)).permutation(len(test.rows))
        arrays = {"label": test.label[order], "cu": test.cu[order]}
        fake = test.label == 1
        src = test.source[fake]
        selected = src >= 0
        for code, name, dim in SPACES:
            matrix = open_features(feature_path(args.features, name), dim, hashes[name])
            probe = Probe(**{f.name: data.get_tensor(f"{name}.{f.name}") for f in fields(Probe)})
            validate_probe(probe, dim)
            logits = probe._logits(
                matrix, test.rows[fake], torch.device("cpu"), probe.source_weight, probe.source_bias
            )
            predictions = logits.numpy().argmax(1)[selected]
            counts = np.zeros((12, 12), dtype=np.int32)
            np.add.at(counts, (src[selected], predictions), 1)
            scores = binary_scores(args.runs / name / "binary_test_predictions.csv", test)[order]
            metrics = calculate(arrays["label"], arrays["cu"], scores, counts)
            expected = [
                float(refs[name][k])
                for k in (
                    "test_eer",
                    "eer_codec_unseen_eval",
                    "source_id_fake_probe_macro_f1_closed_set",
                )
            ]
            np.testing.assert_allclose(metrics, expected, atol=1e-12, rtol=0, err_msg=name)
            arrays[f"{code}_scores"] = scores
            arrays[f"{code}_confusion"] = counts
            LOG.info("Verified %s", code)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, **arrays)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("bundle", "runs", "features", "output"):
        parser.add_argument("--" + key, type=absolute, required=True)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    pack(parser.parse_args())


if __name__ == "__main__":
    main()
