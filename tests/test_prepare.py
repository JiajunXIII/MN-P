"""Small synthetic corpora exercise the public WAV preparation command."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from mnp.prepare import PAPER_FILES, PCM_SHA256, main
from mnp.separation import prepare_audio


def fixture_files(root: Path) -> list[str]:
    manifest = root / "manifest.csv"
    manifest.write_text(
        "id,path,split,label,bucket\n"
        "1,asvspoof2019_la/eval/LA_E_1.wav,test,0,vocoder_eval\n"
        "2,codecfake/test/C7/F07_song_1.wav,test,1,codec_unseen_eval\n"
        "3,codecfake/train/example.wav,train,0,train_dev\n",
        encoding="utf-8",
    )
    asv, codec = root / "LA", root / "Codecfake"
    protocols = asv / "ASVspoof2019_LA_cm_protocols"
    protocols.mkdir(parents=True)
    (protocols / "ASVspoof2019.LA.cm.eval.trl.txt").write_text(
        "spk LA_E_1 - - bonafide\n", encoding="utf-8"
    )
    (codec / "label").mkdir(parents=True)
    (codec / "label/C7.txt").write_text("F07_song_1.flac fake 7\n", encoding="utf-8")
    (codec / "label/train.txt").write_text("example.wav real 0\n", encoding="utf-8")
    signal = np.sin(np.arange(40_000) / 7.5) * 0.4
    for filename in (
        asv / "ASVspoof2019_LA_eval/flac/LA_E_1.flac",
        codec / "test/C7/F07_song_1.flac",
        codec / "train/example.wav",
    ):
        filename.parent.mkdir(parents=True)
        sf.write(filename, np.stack([signal, signal * 0.5], axis=1), 16_000)
    return [
        "--manifest",
        str(manifest),
        "--audio",
        str(root / "audio"),
        "--asvspoof-la",
        str(asv),
        "--codecfake",
        str(codec),
    ]


def test_resume_and_check(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = fixture_files(tmp_path)
    assert main([*args, "--split", "test"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["test"]["written"] == 2
    assert not (tmp_path / "audio/codecfake/train/example.wav").exists()
    saved = tmp_path / "audio/codecfake/test/C7/F07_song_1.wav"
    expected = prepare_audio(tmp_path / "Codecfake/test/C7/F07_song_1.flac")
    np.testing.assert_array_equal(sf.read(saved, dtype="float32")[0], expected[0].numpy())
    timestamp = saved.stat().st_mtime_ns
    assert main(args) == 0
    resumed = json.loads(capsys.readouterr().out)
    assert saved.stat().st_mtime_ns == timestamp
    assert resumed["train"]["written"] == 1 and resumed["test"]["written"] == 0
    assert main([*args[:4], "--check"]) == 0
    checked = json.loads(capsys.readouterr().out)
    assert checked["test"]["pcm_sha256"] == report["test"]["pcm_sha256"]


def test_no_invalid_replacement(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = fixture_files(tmp_path)
    assert main(args) == 0
    capsys.readouterr()
    path = tmp_path / "audio/codecfake/train/example.wav"
    sf.write(path, np.zeros(64_000), 16_000, subtype="PCM_16")
    previous = path.read_bytes()
    assert main(args) == 1
    assert json.loads(capsys.readouterr().out)["train"]["invalid"] == 1
    assert previous == path.read_bytes()


def test_missing_audio_is_read_only(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = fixture_files(tmp_path)
    assert main([*args[:4], "--check"]) == 1
    assert json.loads(capsys.readouterr().out)["test"]["invalid"] == 2
    assert not (tmp_path / "audio").exists()


@pytest.mark.parametrize(
    "bad_path, bucket",
    [
        ("codecfake/test/C7/sample.wav", "codec_seen_eval"),
        ("codecfake/test/A3/sample.wav", "codec_alm_eval"),
        ("asvspoof2019_la/dev/sample.wav", "vocoder_eval"),
        ("asvspoof2019_la/eval/sample.wav", "codec_seen_eval"),
        ("unknown/test/C7/sample.wav", "codec_unseen_eval"),
    ],
)
def test_wrong_subset_or_bucket_fails_before_writing(
    tmp_path: Path, bad_path: str, bucket: str
) -> None:
    args = fixture_files(tmp_path)
    Path(args[1]).write_text(
        f"id,path,split,label,bucket\n3,{bad_path},test,0,{bucket}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid path"):
        main(args)
    assert not (tmp_path / "audio").exists()


@pytest.mark.parametrize(
    "line",
    [
        "../F07_song_1.flac fake 7",
        "F07_song_1.flac real 7",
        "F07_song_1.flac fake 7\nF07_song_1.wav fake 7",
        "F07_song_2.flac fake 7",
        "F07_song_1.flac fake",
    ],
)
def test_bad_protocol_prevents_writes(tmp_path: Path, line: str) -> None:
    args = fixture_files(tmp_path)
    (tmp_path / "Codecfake/label/C7.txt").write_text(line, encoding="utf-8")
    with pytest.raises(ValueError):
        main(args)
    assert not (tmp_path / "audio").exists()


def test_output_links_cannot_escape(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    args = fixture_files(tmp_path)
    (tmp_path / "audio").mkdir()
    branch = tmp_path / "audio/codecfake"
    try:
        branch.symlink_to(tmp_path, target_is_directory=True)
    except OSError:
        # Non-elevated Windows machines may forbid symlinks. Simulate only
        # the system's directory resolution and still exercise the guard.
        resolve = Path.resolve

        def link_target(path: Path, strict: bool = False) -> Path:
            if path.is_relative_to(branch):
                return tmp_path / path.relative_to(branch)
            return resolve(path, strict)

        monkeypatch.setattr(Path, "resolve", link_target)
    with pytest.raises(ValueError, match="outside"):
        main([*args, "--split", "train"])
    assert not (tmp_path / "train/example.wav").exists()


@pytest.mark.parametrize("kind", ["stereo", "short", "rate", "encoding", "corrupt", "rms", "peak"])
def test_audio_contract(tmp_path: Path, capsys: pytest.CaptureFixture[str], kind: str) -> None:
    args = fixture_files(tmp_path)
    path = tmp_path / "audio/codecfake/train/example.wav"
    path.parent.mkdir(parents=True)
    signal = np.full(63_999 if kind == "short" else 64_000, 0.1, dtype=np.float32)
    if kind == "rms":
        signal[1:] = 0.0
    if kind == "peak":
        signal[:] = 0.02
    if kind == "stereo":
        signal = np.stack([signal, signal], axis=1)
    if kind == "corrupt":
        path.write_bytes(b"not a WAV")
    else:
        sf.write(
            path,
            signal,
            8_000 if kind == "rate" else 16_000,
            subtype="FLOAT" if kind == "encoding" else "PCM_16",
        )
    assert main([*args[:4], "--split", "train", "--check"]) == 1
    report = json.loads(capsys.readouterr().out)["train"]
    assert report["invalid"] == 1 and report["pcm_sha256"] is None


def test_digest_detects_valid_audio_change(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = fixture_files(tmp_path)
    assert main([*args, "--split", "train"]) == 0
    expected = json.loads(capsys.readouterr().out)["train"]["pcm_sha256"]
    path = tmp_path / "audio/codecfake/train/example.wav"
    samples, rate = sf.read(path)
    samples[0] += 1 / 32768
    sf.write(path, samples, rate, subtype="PCM_16")
    assert main([*args[:4], "--split", "train", "--check"]) == 0
    assert json.loads(capsys.readouterr().out)["train"]["pcm_sha256"] != expected


def test_verify_paper_manifest_and_pcm(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    args = fixture_files(tmp_path)
    with pytest.raises(ValueError, match="Manifest SHA-256"):
        main([*args, "--verify-paper"])
    assert not (tmp_path / "audio").exists()
    known = hashlib.sha256(Path(args[1]).read_bytes()).hexdigest()
    monkeypatch.setitem(PAPER_FILES, "manifest.csv", known)
    assert main([*args, "--split", "train"]) == 0
    capsys.readouterr()
    filename = tmp_path / "audio/codecfake/train/example.wav"
    samples, rate = sf.read(filename, dtype="int16")
    digest = hashlib.sha256(samples.astype("<i2").tobytes()).hexdigest()
    monkeypatch.setitem(PCM_SHA256, "train", digest)
    command = [*args[:4], "--check", "--split", "train", "--verify-paper"]
    assert main(command) == 0
    assert json.loads(capsys.readouterr().out)["train"]["matches_paper_pcm"]
    samples[-1] -= 1
    sf.write(filename, samples, rate, subtype="PCM_16")
    assert main(command) == 1
    assert not json.loads(capsys.readouterr().out)["train"]["matches_paper_pcm"]


def test_parallel_readback_matches_serial(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = fixture_files(tmp_path)
    assert main([*args, "--workers", "2"]) == 0
    built = json.loads(capsys.readouterr().out)
    assert main([*args[:4], "--check"]) == 0
    serial = json.loads(capsys.readouterr().out)
    for split in serial:
        assert built[split]["pcm_sha256"] == serial[split]["pcm_sha256"]
    assert main([*args[:4], "--check", "--workers", "2"]) == 0
    assert json.loads(capsys.readouterr().out) == serial
