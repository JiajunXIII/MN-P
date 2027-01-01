"""Resumption, row integrity and train-only PCA for Table 1."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mnp.data import sha256
from mnp.features import stems
from mnp.features.__main__ import check_files, check_requirements
from mnp.features.hierarchy import (
    _blocks,
    _restore,
    fit_projection,
    projection_batches,
    resolve_precision,
)
from mnp.features.pipeline import Extraction, projection_indices
from mnp.features.storage import MatrixGroup, sidecar
from mnp.roster import Record


def test_precision_selection_without_loading_weights() -> None:
    assert resolve_precision("cuda", "auto") == "fp16"
    assert resolve_precision("cuda", "fp32") == "fp32"
    assert resolve_precision("cpu", "auto") == "fp32"
    with pytest.raises(ValueError, match="CUDA"):
        resolve_precision("cpu", "fp16")


def test_pre_filter_batches_and_short_pca_tail() -> None:
    assert _blocks(29, 12, 6) == [(0, 12), (12, 29)]
    with pytest.raises(ValueError):
        _blocks(4, 12, 6)
    kept = np.array([0, 2, 4, 6, 8, 9, 10])
    chunks = list(projection_batches(11, kept, 4, 2))
    assert [(i, j, idx.tolist()) for i, j, idx in chunks] == [(4, 8, [0, 2]), (8, 11, [0, 1, 2])]
    with pytest.raises(ValueError, match="boundary"):
        list(projection_batches(11, kept, 4, 3))


def test_b6_uses_low_energy_training_rows_only_for_fitting() -> None:
    rows = [
        Record(
            index,
            f"{i}.wav",
            split,
            0,
            "train_dev",
            "asvspoof2019_la",
            "vocoder",
            "bonafide",
            i,
            "s",
        )
        for i, (index, split) in enumerate([(0, "train"), (-1, "train"), (1, "dev"), (2, "test")])
    ]
    train, kept = projection_indices(rows)
    assert train.tolist() == [0, 1]
    assert kept.tolist() == [0, 2, 3]
    with pytest.raises(ValueError, match="order"):
        projection_indices(rows[::-1])


def test_argument_combinations(tmp_path: Path) -> None:
    paths = (tmp_path / "runtime.csv", tmp_path / "audio", tmp_path / "output")
    with pytest.raises(ValueError, match="B6"):
        Extraction(*paths, ("B1",), "cpu", b6_raw_only=True)
    with pytest.raises(ValueError, match="stem"):
        Extraction(*paths, ("B2-XV",), "cpu", vocals=tmp_path / "v")
    with pytest.raises(ValueError, match="distinct"):
        Extraction(*paths, ("B4-XV",), "cpu", vocals=tmp_path / "v", no_vocals=tmp_path / "v")
    with pytest.raises(ValueError, match="directory"):
        Extraction(
            *paths, ("B2-NV",), "cpu", demucs=tmp_path / "models", save_no_vocals=tmp_path / "audio"
        )
    with pytest.raises(ValueError, match="--save-no-vocals"):
        Extraction(*paths, ("B2-NV",), "cpu", demucs=tmp_path / "models", small_stems_only=True)


def test_file_check_without_decoding(tmp_path: Path) -> None:
    paths = [f"asvspoof2019_la/train/{i}.wav" for i in range(2)]
    rows = [
        Record(i, path, "train", 0, "train_dev", "asvspoof2019_la", "vocoder", "bonafide", i, "s")
        for i, path in enumerate(paths)
    ]
    folder = tmp_path / "asvspoof2019_la/train"
    folder.mkdir(parents=True)
    (tmp_path / paths[0]).write_bytes(b"mock file")
    with pytest.raises(FileNotFoundError, match="1.wav"):
        check_files(tmp_path, rows)
    (tmp_path / paths[1]).write_bytes(b"mock file")
    assert check_files(tmp_path, rows) == 2


def test_check_model_digest_before_output(tmp_path: Path) -> None:
    output = tmp_path / "matrices"
    weights = tmp_path / "xlsr"
    weights.mkdir()
    (weights / "config.json").write_text("{}", encoding="utf8")
    args = Extraction(tmp_path / "runtime.csv", tmp_path, output, ("B6",), "cpu", xlsr=weights)
    with pytest.raises(ValueError, match="SHA-256"):
        check_requirements(args)
    assert not output.exists()


def test_completion_metadata_and_recovery(tmp_path: Path) -> None:
    name = "b1_lfcc"
    info = {"schema": "mnp-features-v1", "runtime_sha256": "f" * 64, "smoke": False}
    group = MatrixGroup(tmp_path, {name: 120}, 2, info, resume=False)
    group.append({name: np.zeros((2, 120), np.float32)})
    group.finish()
    output = tmp_path / f"{name}.npy"
    expected = {
        **info,
        "rows": 2,
        "shape": [2, 120],
        "feature_dim": 120,
        "space_name": name,
        "dtype": "float32",
        "feature_sha256": sha256(output),
    }
    assert sidecar(output) == expected
    restored = MatrixGroup(tmp_path, {name: 120}, 2, info, resume=True)
    assert restored.complete
    with pytest.raises(ValueError, match="configuration"):
        MatrixGroup(tmp_path, {name: 120}, 2, info, resume=True, source_binding="elsewhere")
    output.with_suffix(".json").write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="metadata"):
        MatrixGroup(tmp_path, {name: 120}, 2, info, resume=True)


@pytest.mark.fitting
def test_pca_train_only_and_resume(tmp_path: Path) -> None:
    pytest.importorskip("sklearn")
    from sklearn.decomposition import IncrementalPCA
    from sklearn.preprocessing import StandardScaler

    raw = np.random.default_rng(3407).normal(size=(38, 17)).astype("float32")
    raw[30:] += 100
    train = np.arange(29)
    assert _blocks(len(train), 12, 6) == [(0, 12), (12, 29)]
    with pytest.raises(ValueError):
        _blocks(4, 12, 6)
    kwargs = {"n_components": 6, "batch": 12}
    path = tmp_path / "projection.npz"
    scaler, pca = fit_projection(raw, train, path, "a", **kwargs)
    archived = StandardScaler()
    for i in range(0, 29, 12):
        archived.partial_fit(raw[train[i : i + 12]])
    original = IncrementalPCA(n_components=6, batch_size=12)
    for start, stop in [(0, 12), (12, 29)]:
        original.partial_fit(archived.transform(raw[train[start:stop]]))
    np.testing.assert_array_equal(archived.mean_, scaler.mean_)
    expected = original.transform(archived.transform(raw))
    np.testing.assert_allclose(pca.transform(scaler.transform(raw)), expected)
    restored, model = fit_projection(raw, train, path, "a", resume=True, **kwargs)
    np.testing.assert_allclose(model.transform(restored.transform(raw)), expected)
    with pytest.raises(ValueError, match="different"):
        fit_projection(raw, train, path, "b", resume=True, **kwargs)


def test_protect_partial_rows_and_resume(tmp_path: Path) -> None:
    metadata = {"runtime_sha256": "abc", "smoke": True}
    group = MatrixGroup(tmp_path, {"a": 5, "b": 3}, 8, metadata, resume=False)
    group.append({"a": np.zeros((4, 5), np.float32), "b": np.ones((4, 3), np.float32)})
    with pytest.raises(ValueError, match="rows"):
        group.finish()
    assert not (tmp_path / "a.json").exists()
    with pytest.raises(ValueError, match="configuration"):
        MatrixGroup(tmp_path, {"a": 5, "b": 3}, 8, {**metadata, "runtime_sha256": "x"}, resume=True)
    with pytest.raises(FileExistsError):
        MatrixGroup(tmp_path, {"a": 5, "b": 3}, 8, metadata, resume=False)
    array = np.load(tmp_path / "a.npy", mmap_mode="r+")
    array[0, 1] = 2
    array.flush()
    with pytest.raises(ValueError, match="prefix"):
        MatrixGroup(tmp_path, {"a": 5, "b": 3}, 8, metadata, resume=True)
    array[0, 1] = 0
    array.flush()
    resumed = MatrixGroup(tmp_path, {"a": 5, "b": 3}, 8, metadata, resume=True)
    assert resumed.next == 4
    with pytest.raises(ValueError):
        resumed.append({"a": np.full((4, 5), np.nan, np.float32), "b": np.ones((4, 3), np.float32)})
    assert resumed.next == 4
    resumed.append({"a": np.ones((4, 5), np.float32), "b": np.zeros((4, 3), np.float32)})
    resumed.finish()
    info = sidecar(tmp_path / "a.npy")
    assert info["feature_sha256"] == sha256(tmp_path / "a.npy")
    assert info["runtime_sha256"] == "abc"
    matrix = np.load(tmp_path / "a.npy")
    assert matrix[:4].sum() == 0
    assert matrix[4:].sum() == 20


def test_only_cb_accepts_missing_region(tmp_path: Path) -> None:
    data = np.ones((2, 324), np.float32)
    group = MatrixGroup(tmp_path, {"b2_crossband": 324}, 2, {}, resume=False)
    data[0, 127:] = np.nan
    data[1, 128] = np.nan
    with pytest.raises(ValueError):
        group.append({"b2_crossband": data})
    data[1, 128] = 1
    group.append({"b2_crossband": data})
    group.finish()


def test_projection_binding_on_partial_and_complete_resume(tmp_path: Path) -> None:
    checkpoint = tmp_path / "projection.npz"
    np.savez(checkpoint, components=np.arange(4))
    original = checkpoint.read_bytes()
    args = (tmp_path, {"b6": 2}, 4, {})
    batch = {"b6": np.ones((2, 2), np.float32)}
    group = MatrixGroup(*args, resume=False, projection=checkpoint)
    with pytest.raises(ValueError, match="Lock"):
        group.append(batch)
    group.lock_projection()
    group.append(batch)
    with pytest.raises(ValueError, match="Missing"):
        MatrixGroup(*args, resume=True, projection=tmp_path / "missing.npz")
    checkpoint.write_bytes(original + b"altered")
    with pytest.raises(ValueError, match="SHA-256"):
        MatrixGroup(*args, resume=True, projection=checkpoint)
    checkpoint.write_bytes(original)
    restored = MatrixGroup(*args, resume=True, projection=checkpoint)
    assert restored.next == 2
    restored.append(batch)
    restored.finish()
    assert sidecar(tmp_path / "b6.npy")["projection_sha256"] == sha256(checkpoint)
    assert MatrixGroup(*args, resume=True, projection=checkpoint).complete
    checkpoint.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        MatrixGroup(*args, resume=True, projection=checkpoint)


def test_frozen_projection_shape_and_count_without_fitting(tmp_path: Path) -> None:
    checkpoint = tmp_path / "projection.npz"
    np.savez(
        checkpoint,
        key="key",
        scaler_mean=np.arange(3),
        scaler_var=np.ones(3),
        scaler_scale=np.ones(3),
        components=np.zeros((2, 3)),
        singular_values=np.zeros(2),
        explained_variance_ratio=np.zeros(2),
        explained_variance=np.zeros(2),
        mean=np.zeros(3),
        var=np.ones(3),
        noise_variance=0,
        n_samples_seen=12,
    )
    pca, scaler = SimpleNamespace(n_components=2), SimpleNamespace()
    assert _restore(checkpoint, "key", pca, scaler, frozen_shape=(12, 3)) == 12
    assert scaler.mean_.tolist() == [0, 1, 2]
    assert pca.components_.shape == (2, 3)
    with pytest.raises(ValueError, match="scaler"):
        _restore(checkpoint, "key", pca, scaler, frozen_shape=(12, 4))
    with pytest.raises(ValueError, match="fully fitted"):
        _restore(checkpoint, "key", pca, scaler, frozen_shape=(14, 3))
    with pytest.raises(ValueError, match="different"):
        _restore(checkpoint, "wrong", pca, scaler, frozen_shape=(12, 3))


@pytest.mark.parametrize("small", [False, True])
def test_saved_stem_prefix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, small: bool) -> None:
    rows = [
        Record(
            i, f"{i}.wav", "train", 0, "train_dev", "asvspoof2019_la", "vocoder", "bonafide", i, "s"
        )
        for i in range(4)
    ]
    root = tmp_path / "stems"
    root.mkdir()
    monkeypatch.setattr(stems, "small_stem_ids", lambda _: frozenset((1, 3)))
    monkeypatch.setattr(stems, "_save", lambda path, values: path.write_bytes(values.tobytes()))
    args = (tmp_path, {"b2": 2}, len(rows), {"small_stems_only": small})
    cache = stems.StemCache(root, rows, small_only=small)
    group = MatrixGroup(*args, resume=False, stems=cache)
    batch = {"b2": np.ones((2, 2), np.float32)}
    with pytest.raises(ValueError, match="order"):
        cache.append(rows[2:], batch["b2"])
    cache.append(rows[:2], batch["b2"])
    group.append(batch)
    with pytest.raises(FileNotFoundError, match="Missing saved stem"):
        missing = stems.StemCache(tmp_path / "missing", rows, small_only=small)
        MatrixGroup(*args, resume=True, stems=missing)
    with pytest.raises(ValueError, match="configuration"):
        MatrixGroup(*args[:3], {"small_stems_only": not small}, resume=True, stems=cache)
    path = root / "1.wav"
    saved = path.read_bytes()
    path.write_bytes(b"X" * len(saved))
    with pytest.raises(ValueError, match="prefix"):
        MatrixGroup(*args, resume=True, stems=stems.StemCache(root, rows, small_only=small))
    path.write_bytes(saved)
    restored_cache = stems.StemCache(root, rows, small_only=small)
    restored = MatrixGroup(*args, resume=True, stems=restored_cache)
    assert restored.next == 2
    restored_cache.append(rows[2:], batch["b2"])
    restored.append(batch)
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="prefix"):
        restored.finish()
    assert not (tmp_path / "b2.json").exists()
    path.write_bytes(saved)
    restored.finish()
    assert sidecar(tmp_path / "b2.npy")["stem_count"] == (2 if small else 4)
    assert (root / "0.wav").exists() != small
    assert (root / "3.wav").exists()
    cache = stems.StemCache(root, rows, small_only=small)
    assert MatrixGroup(*args, resume=True, stems=cache).complete
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="prefix"):
        MatrixGroup(*args, resume=True, stems=stems.StemCache(root, rows, small_only=small))
