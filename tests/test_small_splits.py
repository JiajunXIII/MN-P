"""Protocol tests for the bounded mixed experiment."""

import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mnp.data import Row, read_rows, sha256
from mnp.small.splits import (
    B2_HASH,
    ROSTER_HASH,
    SmallInputs,
    _draw,
    _group,
    _serialize,
    rows_for,
    subset,
    verify_rows,
)


def test_prioritized_draws_and_rng_order() -> None:
    pools = [list(range(i * 15, (i + 1) * 15)) for i in range(9)]
    rng = np.random.default_rng(3407)
    train = _draw(pools[:4], 16, rng)
    test = _draw(pools, 29, rng)
    assert len(np.unique(test)) == 29
    assert all(np.diff(test) > 0)
    assert Counter(i // 15 for i in test) == {0: 4, 1: 4, **dict.fromkeys(range(2, 9), 3)}
    rng = np.random.default_rng(3407)
    np.testing.assert_array_equal(train, _draw(pools[:4], 16, rng))
    np.testing.assert_array_equal(test, _draw(pools, 29, rng))
    with pytest.raises(ValueError):
        _draw([[], [1, 2]], 2, rng)


def test_split_group_order() -> None:
    groups = [
        SimpleNamespace(split="dev", domain=domain, label=label)
        for domain in ("vocoder", "codec")
        for label in (0, 1)
    ]
    assert [_group(r) for r in groups] == list(range(4))
    test = [
        SimpleNamespace(split="test", bucket=bucket, label=int(source != "real"), source=source)
        for bucket, sources in (
            ("vocoder_eval", ["real", "A16", "A07"]),
            ("codec_seen_eval", ["real", "F01"]),
            ("codec_unseen_eval", ["real", "F07"]),
            ("codec_alm_eval", ["real", "L1"]),
        )
        for source in sources
    ]
    assert [_group(r) for r in test] == list(range(9))
    test[2].source = "A19"
    assert _group(test[2]) == 1
    test[2].source = "A01"
    with pytest.raises(ValueError):
        _group(test[2])


def test_manifest_round_trip_and_rejection(tmp_path: Path) -> None:
    rows = [Row(7, "x.wav", "train", 1, "train_dev"), Row(2, "y.wav", "dev", 0, "train_dev")]
    target = tmp_path / "manifest.csv"
    target.write_bytes(_serialize(rows))
    assert read_rows(target) == rows
    assert not b"\r" in target.read_bytes()
    with pytest.raises(ValueError):
        verify_rows(rows, 3407)
    with pytest.raises(ValueError):
        rows_for(rows, 3407)


def test_smoke_is_stratified_and_formal_order_unchanged() -> None:
    rows = [Row(i, f"{i}.wav", "train", i % 2, "train_dev") for i in range(22)]
    rows += [Row(25, "a.wav", "dev", 0, "train_dev")]
    assert subset(rows, "train", False) == list(range(22))
    selected = subset(rows, "train", True)
    assert len(selected) == 16 and sum(rows[i].label for i in selected) == 8


def test_only_mnp_needs_features_and_selection_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mnp.small import splits

    seed = 3407
    directory = tmp_path / str(seed)
    directory.mkdir()
    roster = directory / "manifest.csv"
    rows = [Row(1, "one.wav", "train", 1, "train_dev")]
    roster.write_bytes(_serialize(rows))
    monkeypatch.setitem(ROSTER_HASH, seed, sha256(roster))
    monkeypatch.setattr(splits, "verify_rows", lambda _rows, _seed: None)
    assert SmallInputs.load(tmp_path, seed, False).b2 is None
    with pytest.raises(ValueError, match="MN-P needs"):
        SmallInputs.load(tmp_path, seed, True)

    features = directory / "b2.npy"
    np.save(features, np.ones((1, 127), np.float32))
    meta = {"manifest.csv": sha256(roster), "b2.npy": sha256(features), "seed": seed}
    sidecar = directory / "inputs.json"
    sidecar.write_text(json.dumps({**meta, "source": "archive"}), encoding="utf-8")
    with pytest.raises(ValueError, match="Archived"):
        SmallInputs.load(tmp_path, seed, True)
    monkeypatch.setitem(B2_HASH, seed, sha256(features))
    assert SmallInputs.load(tmp_path, seed, True).feature_hash == sha256(features)
    sidecar.write_text(json.dumps({**meta, "source": "features", "seed": 3417}), encoding="utf-8")
    with pytest.raises(ValueError, match="selected"):
        SmallInputs.load(tmp_path, seed, True)
    sidecar.write_text(json.dumps({**meta, "source": "features"}), encoding="utf-8")
    assert SmallInputs.load(tmp_path, seed, True).feature_hash == sha256(features)
    with features.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="selected"):
        SmallInputs.load(tmp_path, seed, True)


def test_verify_rejects_missing_misplaced_or_invalid_audio(tmp_path: Path) -> None:
    import wave

    from mnp.small.verify import header_summary

    paths = ["x.wav"]
    with pytest.raises(ValueError, match="invalid or missing"):
        header_summary(tmp_path, paths)
    with pytest.raises(ValueError, match="outside"):
        header_summary(tmp_path, ["../x.wav"])
    with wave.open(str(tmp_path / "x.wav"), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", ""))
        stream.writeframes(bytes(128000))
    assert header_summary(tmp_path, paths)["valid"] == 1
    with wave.open(str(tmp_path / "wrong.wav"), "wb") as stream:
        stream.setparams((1, 2, 8000, 0, "NONE", ""))
        stream.writeframes(bytes(128000))
    with pytest.raises(ValueError, match="invalid or missing"):
        header_summary(tmp_path, paths + ["wrong.wav"])


def test_verify_cli_is_separate_from_model_execution() -> None:
    from mnp.small.__main__ import parse_args

    args = parse_args(["verify", "--inputs", "data/small", "--system", "mn-s"])
    assert args.action == "verify"
    assert args.inputs == Path("data/small")
    assert args.system == "mn-s"
    assert not hasattr(args, "xlsr")
    assert not hasattr(args, "output")
    assert not hasattr(args, "weights")
