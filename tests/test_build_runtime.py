"""Order and filtering tests for building the three protocols from official lists."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from mnp import build_runtime, roster
from mnp.build_runtime import assign_ids, entries, keep_clip, parse_entry, prepare_clip
from mnp.roster import load_runtime, write_runtime
from mnp.splits import proportional, stratum


def test_eligibility_and_f07() -> None:
    assert parse_entry("codecfake", "train", "F01_SSB009_001.wav fake 1") is None
    assert parse_entry("codecfake", "train", "L3_p210_001.wav fake L3") is None
    assert parse_entry("asvspoof2019_la", "train", "LA_01 LA_T_8509212 - A01 spoof") is None
    item = parse_entry("codecfake", "C7", "F07_p210_001.wav fake 7")
    assert (item.row.label, item.row.source, item.row.bucket) == (1, "F07", "codec_unseen_eval")
    assert item.row.speaker == "p210"
    assert item.row.path == "codecfake/test/C7/F07_p210_001.wav"
    assert item.original == "test/C7/F07_p210_001.wav"
    assert stratum(item.row) == 6


def test_raw_order_and_whole_utterance_energy(tmp_path: Path) -> None:
    official = tmp_path / "label"
    official.mkdir()
    (official / "A1.txt").write_text("p001_s.wav real L1\nL1_p001_t.wav fake L1\n", encoding="utf8")
    parts = list(entries(tmp_path, "codecfake", "A1"))
    assert [e.row.label for e in parts] == [0, 1]
    raw = tmp_path / "test/A1"
    raw.mkdir(parents=True)
    out = tmp_path / "processed"
    sf.write(raw / "p001_s.wav", np.zeros(2000), 16000)
    sf.write(raw / "L1_p001_t.wav", np.full(2000, 0.08), 16000)
    decisions = [prepare_clip(e, tmp_path, tmp_path, out) for e in parts]
    numbered = list(assign_ids(zip(parts, decisions)))
    assert [(r.id, r.source_row) for r in numbered] == [(-1, 0), (0, 1)]
    assert (out / parts[0].row.path).is_file()
    assert not keep_clip(np.full(64000, 0.022, dtype=np.float32))
    assert not keep_clip(np.array([0.04] + [0.0] * 999))
    assert keep_clip(np.full(64000, 0.04))


def test_invalid_name_rejected() -> None:
    with pytest.raises(ValueError):
        parse_entry("codecfake", "dev", "../p210_001.wav real 0")
    with pytest.raises(ValueError):
        parse_entry("codecfake", "dev", "p210_001.wav wrong 0")


def test_frozen_roster_integrity(tmp_path: Path) -> None:
    path = tmp_path / "wrong.csv"
    path.write_text("id,path,split\n", encoding="utf8")
    with pytest.raises(ValueError, match="SHA-256"):
        load_runtime(path)


def test_sampling_reproducibility_and_capacity() -> None:
    pools = {("F01", "p1"): [1, 2, 3], ("F01", "p2"): [7, 8, 9, 10, 11, 12]}
    a = proportional(pools, 6, np.random.default_rng(3407))
    b = proportional(dict(reversed(list(pools.items()))), 6, np.random.default_rng(3407))
    assert a == b and len(set(a)) == 6 and len(set(a) & {1, 2, 3}) == 2
    with pytest.raises(ValueError):
        proportional(pools, 10, np.random.default_rng(3407))


def _arguments(root: Path) -> argparse.Namespace:
    return argparse.Namespace(
        asvspoof_la=root, codecfake=root, audio=root, exclusions=None, fixed_only=True, workers=2
    )


def test_fixed_only_never_uses_raw_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    item = parse_entry("codecfake", "C7", "F07_p210_001.wav fake 7")
    monkeypatch.setattr(build_runtime, "from_official", lambda *_: iter([item]))
    monkeypatch.setattr(build_runtime, "prepare_clip", lambda *_: pytest.fail("unexpected writer"))
    with pytest.raises(FileNotFoundError, match="Missing fixed WAV"):
        list(build_runtime.prepare_all(_arguments(tmp_path)))
    assert not any(tmp_path.iterdir())


def test_metadata_and_fixed_only_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    parts = [
        parse_entry("asvspoof2019_la", "train", "LA_01 LA_T_20 - - bonafide"),
        parse_entry("codecfake", "A1", "p210_001.wav real L1"),
        parse_entry("codecfake", "A2", "p210_001.wav real L2"),
    ]
    monkeypatch.setattr(build_runtime, "from_official", lambda *_: iter(parts))
    monkeypatch.setattr(build_runtime, "prepare_clip", lambda *_: pytest.fail("unexpected writer"))
    monkeypatch.setattr(build_runtime, "check_fixed", lambda p: p.parent.name != "A1")
    fixed = list(assign_ids(build_runtime.prepare_all(_arguments(tmp_path))))
    assert [(r.source, r.id, r.source_row) for r in fixed] == [
        ("bonafide", 0, 0),
        ("L1", -1, 1),
        ("L2", 1, 2),
    ]
    monkeypatch.setattr(build_runtime, "check_fixed", lambda *_: pytest.fail("unexpected read"))
    monkeypatch.setattr(build_runtime, "SOURCE_COUNT", 3)
    monkeypatch.setattr(build_runtime, "NORMAL_COUNT", 2)
    args = _arguments(tmp_path)
    args.fixed_only = False
    args.exclusions = tmp_path / "excluded.txt"
    args.exclusions.write_text("1\n", encoding="utf-8-sig")
    assert list(assign_ids(build_runtime.prepare_all(args))) == fixed


@pytest.mark.parametrize("bad", ["-1\n", "1\n1\n", "1\n0\n", "3\n", "0\n1\n"])
def test_exclusion_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad: str) -> None:
    monkeypatch.setattr(build_runtime, "SOURCE_COUNT", 3)
    monkeypatch.setattr(build_runtime, "NORMAL_COUNT", 2)
    p = tmp_path / "excluded.txt"
    p.write_text(bad, encoding="utf8")
    with pytest.raises(ValueError, match="sorted"):
        build_runtime.read_exclusions(p)


def test_fixed_only_incompatible_actions(tmp_path: Path) -> None:
    shared = [
        "--asvspoof-la",
        "LA",
        "--codecfake",
        "Codecfake",
        "--fixed-only",
        "--output",
        str(tmp_path / "runtime.csv"),
    ]
    for option in (["--exclusions", "excluded.txt"], ["--audio", str(tmp_path)]):
        with pytest.raises(SystemExit) as caught:
            build_runtime.main([*shared, *option])
        assert caught.value.code == 2
    assert not any(tmp_path.iterdir())


def test_runtime_exclusive_and_digest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = tmp_path / "roster.csv"
    existing = tmp_path / "roster.partial.csv"
    existing.write_bytes(b"unrelated")
    item = parse_entry("codecfake", "C7", "F07_p210_001.wav fake 7")
    rows = list(assign_ids([(item, True)]))
    with pytest.raises(ValueError, match="SHA-256"):
        write_runtime(output, rows)
    assert not output.exists() and existing.read_bytes() == b"unrelated"
    content = (
        ",".join(roster.COLUMNS)
        + "\n"
        + "0,codecfake/test/C7/F07_p210_001.wav,test,1,codec_unseen_eval,codecfake,codec,F07,0,p210\n"
    ).encode()
    digest = hashlib.sha256(content).hexdigest()
    monkeypatch.setattr(roster, "RUNTIME_SHA256", digest)
    monkeypatch.setattr(roster, "NORMAL_COUNT", 1)
    assert write_runtime(output, rows) == digest
    assert output.read_bytes() == content
    assert load_runtime(output) == rows
    with pytest.raises(FileExistsError):
        write_runtime(output, [])
    assert output.read_bytes() == content
