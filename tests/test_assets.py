"""Subset downloads should not silently ignore an unknown or missing asset."""

import hashlib
from pathlib import Path
from runpy import run_path

import pytest

VERIFY = run_path(str(Path(__file__).resolve().parents[1] / "tools/verify_assets.py"))["verify"]


def test_missing_and_corrupt_files(tmp_path: Path) -> None:
    digest = hashlib.sha256(b"abc").hexdigest()
    manifest = tmp_path / "files.sha256"
    manifest.write_text(f"{digest}  a/b\n{digest}  c/d\n", encoding="utf-8")
    (tmp_path / "a").mkdir()
    file = tmp_path / "a/b"
    file.write_bytes(b"abc")
    assert VERIFY(tmp_path, manifest, ["a"])
    assert VERIFY(tmp_path, manifest, ["a/b"])
    assert not VERIFY(tmp_path, manifest, [])
    with pytest.raises(ValueError):
        VERIFY(tmp_path, manifest, ["other"])
    file.write_bytes(b"bad")
    assert not VERIFY(tmp_path, manifest, ["a"])


@pytest.mark.parametrize("path", ["../file", "/file", "D:/file", "a\\file"])
def test_relative_paths_only(tmp_path: Path, path: str) -> None:
    manifest = tmp_path / "files.sha256"
    manifest.write_text("0" * 64 + "  " + path + "\n", encoding="utf8")
    with pytest.raises(ValueError):
        VERIFY(tmp_path, manifest, [])
