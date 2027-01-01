"""Recreate the Table 2 roster with the original group quotas and one RNG stream."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np

from .data import PAPER_FILES, check_b2, check_paper_split, sha256
from .matrices import load_b2_matrix
from .protocol import RUNTIME_SHA256
from .roster import Record, load_runtime

LOG = logging.getLogger(__name__)
MANIFEST_SEED = 20_260_711
SOURCES = tuple(f"F{i:02d}" for i in range(1, 7))
SEEN = {"A16", "A19"}
UNSEEN = {f"A{i:02d}" for i in range(7, 20)} - SEEN
GroupMap = dict[tuple[str, str], list[int]]


def proportional(pools: GroupMap, target: int, rng: np.random.Generator) -> list[int]:
    """Capacity-aware largest remainder. Pool order and RNG calls are part of the split."""
    keys = sorted(pools)
    sizes = np.asarray([len(pools[k]) for k in keys], dtype=np.int64)
    if target < 0 or target > sizes.sum():
        raise ValueError(f"Cannot sample {target} rows without replacement")
    if not target:
        return []
    exact = target * sizes.astype(np.float64) / float(sizes.sum())
    quotas = np.floor(exact).astype(np.int64)
    order = sorted(range(len(keys)), key=lambda i: (-float(exact[i] - quotas[i]), str(keys[i])))
    quotas[order[: target - int(quotas.sum())]] += 1
    result = []
    for key, n in zip(keys, quotas, strict=True):
        pool = pools[key]
        positions = rng.choice(len(pool), size=int(n), replace=False)
        result.extend(pool[j] for j in positions)
    return sorted(result)


def stratum(row: Record) -> int:
    """ASV real, equivalent, unseen, then real/fake for seen codec, F07 and ALM."""
    if row.bucket == "vocoder_eval":
        if not row.label:
            return 0
        if row.source in SEEN:
            return 1
        if row.source in UNSEEN:
            return 2
        raise ValueError("Unexpected ASV test source")
    offsets = {"codec_seen_eval": 3, "codec_unseen_eval": 5, "codec_alm_eval": 7}
    return offsets[row.bucket] + row.label


def matched(rows: list[Record], split: str, rng: np.random.Generator) -> list[int]:
    asv = []
    codec: dict[str, GroupMap] = defaultdict(lambda: defaultdict(list))
    n_real = 0
    for row in rows:
        if row.split != split:
            continue
        if row.domain == "vocoder":
            asv.append(row.id)
            n_real += int(not row.label)
        else:
            group = row.source if row.label else "real"
            codec[group][(row.source, row.speaker)].append(row.id)
    if set(codec) != {"real", *SOURCES}:
        raise ValueError("Unknown training source, expected F01-F06 and bona fide")
    selected = asv + proportional(codec["real"], n_real, rng)
    low = np.random.default_rng(MANIFEST_SEED).permutation(SOURCES)[0]
    base, extra = divmod(len(asv) - n_real, len(SOURCES))
    if extra not in (0, len(SOURCES) - 1):
        raise ValueError("Unexpected codec quota")
    for source in SOURCES:
        quota = base + int(bool(extra) and source != low)
        selected.extend(proportional(codec[source], quota, rng))
    return sorted(selected)


def select(rows: list[Record]) -> list[Record]:
    rng = np.random.default_rng(MANIFEST_SEED)
    chosen = matched(rows, "train", rng) + matched(rows, "dev", rng)
    groups: list[GroupMap] = [defaultdict(list) for _ in range(9)]
    for row in rows:
        if row.split == "test":
            groups[stratum(row)][(row.source, row.speaker)].append(row.id)
    test = []
    for pool in groups:
        test.extend(proportional(pool, 4444, rng))
    result = [rows[i] for i in chosen + sorted(test)]
    check_paper_split([r.as_row() for r in result])
    return result


def manifest_bytes(rows: list[Record]) -> bytes:
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["id", "path", "split", "label", "bucket"])
    writer.writerows((r.id, r.path, r.split, r.label, r.bucket) for r in rows)
    return buf.getvalue().encode("utf8")


def manifest_digest(rows: list[Record]) -> str:
    return hashlib.sha256(manifest_bytes(rows)).hexdigest()


def write_inputs(path: Path, rows: list[Record], features: Path | None = None) -> None:
    """Export one verified roster and, optionally, its aligned pooled residual cache."""
    feature_path = path.parent / "b2.npy"
    record = path.parent / "inputs.json"
    if features is not None and path.name != "manifest.csv":
        raise ValueError("Use --output DIR/manifest.csv with --features")
    paths = (path, feature_path, record) if features is not None else (path,)
    for target in paths:
        if target.exists():
            raise FileExistsError(target)
    payload = manifest_bytes(rows)
    digest = hashlib.sha256(payload).hexdigest()
    if digest != PAPER_FILES["manifest.csv"]:
        raise ValueError("Generated split does not match the frozen paper manifest")
    if features is not None:
        matrix = load_b2_matrix(features, RUNTIME_SHA256)
        subset = matrix[[r.id for r in rows]]
        check_b2(subset)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("xb") as stream:
        stream.write(payload)
    if features is None:
        return
    with feature_path.open("xb") as stream:
        np.save(stream, subset, allow_pickle=False)
    b2_hash = sha256(feature_path)
    hashes = {"manifest.csv": digest, "b2.npy": b2_hash}
    if b2_hash != PAPER_FILES["b2.npy"]:
        hashes.update(
            {
                "source": "recomputed",
                "runtime_sha256": RUNTIME_SHA256,
                "full_matrix_sha256": sha256(features),
            }
        )
        LOG.info("Locally generated B2 cache. Use --recomputed for MN-P.")
    with record.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(hashes, stream, indent=2)
        stream.write("\n")


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New Table 2 manifest.csv")
    parser.add_argument("--features", type=Path, help="Optional full B2-NV .npy file for MN-P")
    return parser


def main() -> None:
    parser = make_parser()
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    write_inputs(args.output, select(load_runtime(args.runtime)), args.features)
    LOG.info("Verified Table 2 roster for the four main systems and four baselines")


if __name__ == "__main__":
    main()
