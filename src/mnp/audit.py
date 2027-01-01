"""Audit row identities and the B2 handoff across the three tables without fitting or scoring."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import fields
from pathlib import Path

import numpy as np
from safetensors import safe_open

from .data import Inputs, Row, sha256
from .fit_screening import select_targets
from .matrices import checked_matrix, matrix_digests
from .protocol import B2_NAME, RUNTIME_SHA256, SEEDS, SPACES
from .roster import Record, load_runtime
from .screening import FORMAT, TestSet
from .small.splits import SmallInputs, rows_for
from .splits import select


def audit_selection(
    expected: list[Row],
    inputs: Inputs | SmallInputs,
    matrix: np.ndarray,
) -> dict:
    """Verify identifiers, paths, labels, buckets and every selected 127-D vector."""
    if inputs.rows != expected:
        raise ValueError("Selected manifest differs from the rebuilt roster")
    if inputs.b2 is None:
        raise ValueError("Missing selected B2 rows")
    for start in range(0, len(expected), 4096):
        rows = expected[start : start + 4096]
        current = inputs.b2[start : start + len(rows)]
        if not np.array_equal(matrix[[r.id for r in rows]], current):
            raise ValueError(f"Misaligned B2 vectors in the block starting at row {start}")
    return {
        "counts": dict(Counter(row.split for row in expected)),
        "aligned_rows": len(expected),
        "b2_sha256": inputs.feature_hash,
    }


def bundle_identity(path: Path, hashes: dict[str, str]) -> str:
    """Read the four test-index arrays and matrix digests. Leave all model tensors untouched."""
    with safe_open(str(path), framework="np") as bundle:
        if json.loads((bundle.metadata() or {}).get(FORMAT, "null")) != hashes:
            raise ValueError("Screening bundle and matrix digests disagree")
        rows = TestSet(**{f.name: bundle.get_tensor(f"test.{f.name}") for f in fields(TestSet)})
        rows.validate()
    return sha256(path)


def audit_matrices(
    root: Path, runtime: list[Record], bundle: Path | None
) -> tuple[dict, np.ndarray]:
    targets = select_targets(runtime, False)
    reference = matrix_digests()
    hashes, matrices = {}, {}
    b2 = None
    for code, name, dim in SPACES:
        values, digest = checked_matrix(root, name, dim)
        hashes[name] = digest
        matrices[code] = {
            "sha256": digest,
            "archived_bytes": digest == reference[name + ".npy"],
            "shape": list(values.shape),
        }
        if name == B2_NAME:
            b2 = values
    if b2 is None or not np.isfinite(b2).all():
        raise ValueError("Expected a finite full B2-NV matrix")
    test = targets.test
    summary = {
        "counts": dict(Counter(row.split for row in runtime)),
        "cu_rows": int(test.cu.sum()),
        "closed_source_rows": int((test.source >= 0).sum()),
        "test_identity_sha256": test.fingerprint(),
        "matrices": matrices,
        "bundle_sha256": bundle_identity(bundle, hashes) if bundle else None,
    }
    return summary, b2


def audit(args: argparse.Namespace) -> dict:
    runtime = load_runtime(args.runtime)
    screening, b2 = audit_matrices(args.features, runtime, args.bundle)
    main = Inputs.load(args.inputs, recomputed=args.recomputed)
    main_check = audit_selection([r.as_row() for r in select(runtime)], main, b2)
    small = {}
    unique = set()
    for seed in SEEDS:
        selected = SmallInputs.load(args.small, seed, True)
        small[seed] = audit_selection(rows_for(runtime, seed), selected, b2)
        unique.update(row.id for row in selected.rows)
    if len(unique) != 14434:
        raise ValueError("Unexpected number of distinct Table 3 IDs")
    return {
        "runtime_sha256": RUNTIME_SHA256,
        "table1": screening,
        "table2": main_check,
        "table3": {"seeds": small, "distinct": len(unique)},
    }


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime", "features", "inputs", "small"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--recomputed", action="store_true", help="Accept locally generated B2")
    parser.add_argument("--bundle", type=Path, help="Optional matching screening.safetensors")
    parser.add_argument("--output", type=Path, help="New JSON file instead of stdout")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = make_parser().parse_args(argv)
    if args.output and (args.output.suffix.lower() != ".json" or args.output.exists()):
        raise ValueError("Use a new .json file")
    result = json.dumps(audit(args), indent=2, allow_nan=False) + "\n"
    if args.output is None:
        sys.stdout.write(result)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf8", newline="\n") as stream:
            stream.write(result)


if __name__ == "__main__":
    main()
