"""Verify all or part of a local MN-P asset download with the Python standard library."""

from __future__ import annotations

import argparse
import hashlib
import logging
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

LOG = logging.getLogger(__name__)
DEFAULT = Path(__file__).resolve().parents[1] / "protocol" / "assets.sha256"


def entries(manifest: Path) -> dict[str, str]:
    files = {}
    for line in manifest.read_text(encoding="utf-8-sig").splitlines():
        digest, name = line.split("  ", 1)
        path = PurePosixPath(name)
        if (
            len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
            or not name
            or not path.parts
            or path.is_absolute()
            or ".." in path.parts
            or "\\" in name
            or ":" in name
            or name in files
            or str(path) != name
        ):
            raise ValueError("Invalid hash manifest")
        files[name] = digest
    if not files:
        raise ValueError("Empty hash manifest")
    return files


def verify(root: Path, manifest: Path, only: Sequence[str]) -> bool:
    files = entries(manifest)
    required = set()
    for item in only:
        selected = {
            name for name in files if name == item or name.startswith(item.rstrip("/") + "/")
        }
        if not selected:
            raise ValueError(f"Unknown file or group: {item}")
        required.update(selected)
    ok = True
    root = root.resolve()
    for name in sorted(required or files):
        path = root / name
        if not path.resolve().is_relative_to(root):
            raise ValueError("Asset link outside the selected directory")
        if not path.is_file():
            LOG.error("Missing %s", name)
            ok = False
            continue
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for data in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(data)
        if digest.hexdigest() != files[name]:
            LOG.error("SHA-256 mismatch for %s", name)
            ok = False
        else:
            LOG.info("OK  %s", name)
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--only", nargs="+", default=[], help="Selected groups or relative file names"
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    return 0 if verify(args.root, args.manifest, args.only) else 1


if __name__ == "__main__":
    raise SystemExit(main())
