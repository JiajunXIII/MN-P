"""Verify local MN-P Hub downloads and assemble offline evaluation or training inputs."""

from __future__ import annotations

import argparse
import hashlib
import logging
import re
import shutil
import stat
import zipfile
import zlib
from collections.abc import Iterator, Sequence
from pathlib import Path, PurePosixPath, PureWindowsPath

LOG = logging.getLogger(__name__)
PROTOCOL = Path(__file__).resolve().parents[1] / "protocol"
WAV_MANIFEST = "05-audio/WAV_SHA256SUMS.txt"
WAV_BYTES = 128_044
CORPORA = ("asvspoof2019_la", "codecfake")
TABLE2_AUDIO = ("shared", "table2-only")
MNS_AUDIO = ("shared", "table3-only", "table3-no-vocals")
# Each profile selects plain files, audio packages and exact counts of original/residual WAVs.
TASKS = {
    "all": (59, TABLE2_AUDIO + MNS_AUDIO[1:], 43_538, 5_888),
    "mn-p-aasist": (6, TABLE2_AUDIO, 39_996, 0),
    "table1": (13, (), 0, 0),
    "table2": (27, TABLE2_AUDIO, 39_996, 0),
    "table3-mns": (6, MNS_AUDIO, 5_888, 5_888),
    "scores": (2, (), 0, 0),
    "training": (11, (), 0, 0),
}
NEED_MODEL = {"all", "mn-p-aasist", "table2", "table3-mns"}
PlainFiles = dict[str, tuple[Path, str]]


def _safe_name(name: str) -> None:
    rel = PurePosixPath(name)
    if (
        not rel.parts
        or rel.is_absolute()
        or ".." in rel.parts
        or str(rel) != name
        or not re.fullmatch(r"[a-zA-Z0-9_./-]+", name)
        or any(p.endswith(".") or PureWindowsPath(p).is_reserved() for p in rel.parts)
    ):
        raise ValueError(f"Unsafe release path: {name!r}")


def _local(base: Path, name: str) -> Path:
    """Accept ordinary files under the explicitly selected root, never link escapes."""
    _safe_name(name)
    target = base / name
    if target.resolve() != target or target.is_symlink():
        raise ValueError(f"Refusing linked release path: {target}")
    return target


def _entries(file: Path) -> dict[str, str]:
    result = {}
    seen = set()
    for line in file.read_text(encoding="utf-8-sig").splitlines():
        digest, name = line.split("  ", 1)
        _safe_name(name)
        if name.casefold() in seen or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"Invalid or duplicate SHA-256 entry: {name!r}")
        result[name] = digest
        seen.add(name.casefold())
    if not result:
        raise ValueError(f"Empty release manifest: {file}")
    return result


def _verify(file: Path, digest: str) -> None:
    if not file.is_file():
        raise FileNotFoundError(f"Missing release file: {file}")
    result = hashlib.sha256()
    with file.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    if result.hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch: {file}")


def _wanted(name: str, task: str) -> bool:
    if task == "all":
        return True
    if task == "training":
        return name.startswith("04-training/")
    if task == "scores":
        return name.startswith("02-scores/")
    if task == "table1":
        return name.startswith(("03-evaluation/assets/screening/", "03-evaluation/data/features/"))
    if task == "table3-mns":
        return name.startswith(("01-model/assets/ablation/", "03-evaluation/assets/ablation/"))
    if name.startswith("03-evaluation/assets/inputs/"):
        return True
    if task == "mn-p-aasist":
        return name.startswith("01-model/assets/weights/mn-p-aasist-")
    return name.startswith(("01-model/assets/weights/", "01-model/assets/baselines/"))


def _plain_files(
    task: str, model: Path | None, dataset: Path, catalog: dict[str, str]
) -> PlainFiles:
    sources = [(dataset, catalog, ("02-scores/", "03-evaluation/", "04-training/"))]
    if task in NEED_MODEL:
        if model is None:
            raise ValueError(f"--model-dir is required for {task}")
        sources.append((model, _entries(PROTOCOL / "hf-model.sha256"), ("01-model/",)))
    files = {}
    seen = set()
    for directory, entries, groups in sources:
        for name, digest in entries.items():
            if name.startswith("05-audio/") or not _wanted(name, task):
                continue
            local = name.partition("/")[2]
            if not name.startswith(groups) or not local.startswith(("assets/", "data/features/")):
                raise ValueError(f"Unexpected package layout: {name}")
            if local.casefold() in seen:
                raise ValueError(f"Multiple sources for {local}")
            seen.add(local.casefold())
            files[local] = (_local(directory, name), digest)
    if len(files) != TASKS[task][0]:
        raise ValueError(f"Incomplete release catalog for {task}")
    for file, digest in files.values():
        _verify(file, digest)
    LOG.info("Verified %d direct payloads for %s", len(files), task)
    return files


def _archive_files(
    task: str, dataset: Path, catalog: dict[str, str]
) -> tuple[list[Path], dict[str, str]]:
    parts = TASKS[task][1]
    if not parts:
        return [], {}
    archives = []
    for name in [WAV_MANIFEST, *(f"05-audio/{c}-{p}.zip" for c in CORPORA for p in parts)]:
        if name not in catalog:
            raise ValueError(f"Missing trusted digest for {name}")
        path = _local(dataset, name)
        _verify(path, catalog[name])
        if name != WAV_MANIFEST:
            archives.append(path)
            LOG.info("Verified archive digest for %s", path.name)
    return archives, _entries(dataset / WAV_MANIFEST)


def _members(
    archive: zipfile.ZipFile, source: Path, digests: dict[str, str]
) -> Iterator[tuple[zipfile.ZipInfo, str]]:
    corpus = source.name.split("-", 1)[0]
    subdir = "no_vocals" if source.name.endswith("-no-vocals.zip") else "fixed_4s_16k"
    for info in archive.infolist():
        name = info.filename
        _safe_name(name)
        mode = stat.S_IFMT(info.external_attr >> 16)
        if (
            info.orig_filename != name
            or not name.startswith(f"data/{subdir}/{corpus}/")
            or not name.endswith(".wav")
            or name not in digests
            or mode not in (0, stat.S_IFREG)
            or info.flag_bits & 1
            or info.file_size != WAV_BYTES
        ):
            raise ValueError(f"Unexpected WAV member in {source.name}: {name!r}")
        yield info, digests[name]


def _audio_files(task: str, sources: list[Path], digests: dict[str, str]) -> dict[str, str]:
    selected = {}
    for source in sources:
        with zipfile.ZipFile(source) as archive:
            for member, digest in _members(archive, source, digests):
                if member.filename in selected:
                    raise ValueError(f"Duplicate audio member: {member.filename}")
                selected[member.filename] = digest
    originals = sum(k.startswith("data/fixed_4s_16k/") for k in selected)
    if (originals, len(selected) - originals) != TASKS[task][2:]:
        raise ValueError(f"Unexpected test waveform counts for {task}")
    if task == "all" and selected != digests:
        raise ValueError("WAV manifest differs from the combined archives")
    return selected


def _destinations(root: Path, files: PlainFiles, waves: dict[str, str]) -> dict[str, Path]:
    """Check all conflicts before creating any new file."""
    new = {}
    expected = {name: digest for name, (_, digest) in files.items()}
    expected.update(waves)
    for name, digest in expected.items():
        target = _local(root, name)
        if target.exists():
            _verify(target, digest)
        else:
            new[name] = target
    return new


def _transfer_audio(sources: list[Path], waves: dict[str, str], new: dict[str, Path]) -> None:
    """Read each WAV into bounded memory. Check its digest before any exclusive write."""
    for source in sources:
        with zipfile.ZipFile(source) as archive:
            for member, digest in _members(archive, source, waves):
                buf = archive.read(member)
                if len(buf) != WAV_BYTES or hashlib.sha256(buf).hexdigest() != digest:
                    raise ValueError(f"WAV SHA-256 mismatch: {member.filename}")
                if member.filename in new:
                    target = new[member.filename]
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open("xb") as stream:
                        stream.write(buf)
                    _verify(target, digest)
        LOG.info("Verified %s", source.name)


def prepare(args: argparse.Namespace) -> None:
    task = args.task
    model = args.model_dir.resolve() if args.model_dir else None
    dataset = args.dataset_dir.resolve()
    catalog = _entries(PROTOCOL / "hf-dataset.sha256")
    files = _plain_files(task, model, dataset, catalog)
    archives, hashes = _archive_files(task, dataset, catalog)
    waves = _audio_files(task, archives, hashes)
    LOG.info("Source files: %d direct, %d ZIP, %d WAV", len(files), len(archives), len(waves))
    if args.check_only:
        _transfer_audio(archives, waves, {})
        LOG.info("Source verification passed. No output was written.")
        return
    root = args.root.resolve()
    for src in (dataset, model):
        if src and (
            root.is_relative_to(src)
            or src.is_relative_to(root / "data")
            or src.is_relative_to(root / "assets")
        ):
            raise ValueError("Keep Hub downloads separate from the output assets/ and data/")
    new = _destinations(root, files, waves)
    _transfer_audio(archives, waves, new)
    for name, (file, digest) in files.items():
        if name in new:
            target = new[name]
            target.parent.mkdir(parents=True, exist_ok=True)
            with file.open("rb") as r, target.open("xb") as w:
                shutil.copyfileobj(r, w, 1024 * 1024)
            _verify(target, digest)
    LOG.info(
        "Ready under %s. Created %d, reused %d.", root, len(new), len(files) + len(waves) - len(new)
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--dataset-dir", type=Path, required=True, help="Local Dataset repo root")
    parser.add_argument("--model-dir", type=Path, help="Local Model repo root for detector tasks")
    parser.add_argument("--task", choices=tuple(TASKS), default="all")
    parser.add_argument("--root", type=Path, default=Path("."), help="Parent of assets/ and data/")
    parser.add_argument("--check-only", action="store_true", help="Read and verify sources only")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        prepare(args)
    except (OSError, ValueError, RuntimeError, EOFError, zipfile.BadZipFile, zlib.error) as exc:
        LOG.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
