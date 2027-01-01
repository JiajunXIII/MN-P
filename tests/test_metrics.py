"""Regression tests for score replay, independent of Torch and audio files."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mnp.metrics import evaluate, operating_point
from mnp.replay import SEEDS, TABLES, compare, main, replay


def test_ties_are_grouped_before_choosing_the_first_closest_point() -> None:
    labels = np.array([0, 1, 0, 1])
    scores = np.array([0.9, 0.8, 0.8, 0.6])
    expected = pytest.approx((0.125, 0.75, 0.9))
    assert operating_point(labels, scores) == expected
    assert operating_point(labels[::-1], scores[::-1]) == expected
    assert operating_point(labels, np.full(4, 0.5)) == pytest.approx((0.5, 0.5, 0.500001))


def test_threshold_equality_is_fake_and_cu_uses_the_same_dev_cutoff() -> None:
    labels = np.array([1, 0, 1, 0])
    scores = np.array([0.6, 0.4, 0.2, 0.1])
    cu = np.array([True, True, False, False])
    result = evaluate(labels, scores, cu, threshold=0.6)
    assert result == pytest.approx(
        {"auc": 0.75, "eer": 0.5, "fake_miss": 0.5, "cu_eer": 0, "cu_fake_miss": 0}
    )
    higher = evaluate(labels, scores, cu, threshold=0.7)
    assert higher["eer"] == result["eer"]
    assert higher["cu_fake_miss"] == 1


@pytest.mark.parametrize(
    ("labels", "scores"),
    [
        ([], []),
        ([0, 1], [0]),
        ([0, 0], [0, 1]),
        ([0, 1.5], [0, 1]),
        ([0, 1], [np.inf, 1]),
        ([0, 1], [np.nan, 1]),
        ([0, 1], [[0], [1]]),
    ],
)
def test_invalid_roc_inputs_are_rejected(labels: list[float], scores: list[Any]) -> None:
    with pytest.raises(ValueError):
        operating_point(np.array(labels), np.array(scores))


@pytest.mark.parametrize(
    ("cu", "threshold"),
    [([0, 1], np.nan), ([1, 1], np.inf), ([0, 1], 0.2), ([1, 2], 0.1), ([1], 0.5)],
)
def test_reject_missing_class_invalid_mask_or_nonfinite_threshold(
    cu: list[int], threshold: float
) -> None:
    with pytest.raises(ValueError):
        evaluate(np.array([1, 0]), np.array([0.6, 0.3]), np.array(cu), threshold)


def _fixture() -> dict[str, np.ndarray]:
    """Use the full row counts and make one seed deliberately inverted."""
    arrays: dict[str, np.ndarray] = {}
    for table in TABLES:
        labels = (np.arange(table.rows) < table.fake).astype(np.uint8)
        cu = np.zeros(table.rows, dtype=bool)
        cu[table.fake - table.cu_pairs : table.fake + table.cu_pairs] = True
        for seed in SEEDS:
            group = table.group(seed)
            arrays[f"{group}_labels"] = labels.copy()
            arrays[f"{group}_cu"] = cu.copy()
            # Put the inverted run inside the margin of the perfect runs.
            # A single ROC over all seeds would incorrectly give AUC 8/9.
            inverted = seed == SEEDS[0]
            scores = np.where(labels, 0.61, 0.65) if inverted else labels.astype(float)
            for system in table.systems:
                key = table.key(system, seed)
                arrays[f"{key}_scores"] = scores.copy()
                arrays[f"{key}_threshold"] = np.array(0.7 if inverted else 0.5)
    return arrays


def test_replay_reports_per_seed_then_averages_metrics(tmp_path: Path) -> None:
    path = tmp_path / "scores.npz"
    np.savez_compressed(path, **_fixture())
    with np.load(path, allow_pickle=False) as archive:
        runs, means = replay(archive)
    assert len(runs) == 33
    assert len(means) == 11
    assert runs[2, "mn-p-aasist", 3407]["eer"] == 1
    assert means[2, "mn-p-aasist"]["auc"] == pytest.approx(2 / 3)
    assert means[2, "mn-p-aasist"]["eer"] == pytest.approx(1 / 3)
    assert means[3, "mn-p"]["cu_fake_miss"] == pytest.approx(1 / 3)
    reference = Path(__file__).resolve().parents[1] / "protocol" / "reference.csv"
    assert not compare(means, reference)


@pytest.mark.parametrize("change", ("seed", "id", "cu", "shape", "score", "cutoff"))
def test_archive_rejects_inconsistent_or_unexpected_arrays(change: str) -> None:
    arrays = _fixture()
    key = TABLES[0].key("mn-p-aasist", 3407)
    if change == "seed":
        arrays.pop(f"{key}_threshold")
    elif change == "id":
        arrays["sample_id"] = np.array(["do-not-publish"])
    elif change == "cu":
        arrays["t2_cu"][0] = True
    elif change == "shape":
        arrays[f"{key}_scores"] = np.zeros(10)
    elif change == "score":
        arrays[f"{key}_scores"][0] = -0.01
    else:
        arrays[f"{key}_threshold"] = np.array([0.5])
    with pytest.raises(ValueError):
        replay(arrays)


def test_exporter_reorders_rows_and_rejects_mismatches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    from pack_scores import read_run

    path = tmp_path / "predictions.csv"
    fields = ["runtime_row_idx", "label_binary", "bucket", "spoof_score", "pred_label"]
    rows = [(8, 1, "codec_unseen_eval", 0.5, 1), (4, 0, "vocoder_eval", 0.2, 0)]
    (tmp_path / "dev_metrics.json").write_text('{"dev_eer_threshold":0.5}')

    def write_rows(items: list[tuple[int, int, str, float, int]]) -> None:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(fields)
            writer.writerows(items)

    write_rows(rows)
    original = read_run(path)
    write_rows(rows[::-1])
    reordered = read_run(path)
    np.testing.assert_array_equal(original.ids, [4, 8])
    np.testing.assert_array_equal(original.scores, reordered.scores)
    np.testing.assert_array_equal(original.cu, [False, True])
    write_rows([rows[0], rows[0]])
    with pytest.raises(ValueError, match="duplicate"):
        read_run(path)
    write_rows([(8, 1, "codec_unseen_eval", 0.5, 0)])
    with pytest.raises(ValueError, match="pred_label"):
        read_run(path)


def test_cli_contract_and_reference_validation(tmp_path: Path) -> None:
    path = tmp_path / "scores.npz"
    ref = tmp_path / "ref.csv"
    np.savez_compressed(path, **_fixture())
    header = "table,system,metric,paper_percent,archive_percent"
    rows = []
    for table in TABLES:
        for system in table.systems:
            for metric in table.metrics:
                percent = "66.667" if metric == "auc" else "33.333"
                rows.append(f"{table.number},{system},{metric},{percent},{percent}")
    ref.write_text("\n".join([header, *rows]), encoding="utf-8")
    args = [str(path), "--reference", str(ref), "--by-seed"]
    assert main(args) == 0
    ref.write_text(ref.read_text().replace("66.667", "99.998"), encoding="utf-8")
    assert main(args) == 1
    for broken in ([header, *rows[:-1]], [header, *rows, rows[0]]):
        ref.write_text("\n".join(broken), encoding="utf-8")
        with pytest.raises(SystemExit, match="2"):
            main(args)
    invalid = tmp_path / "scores.npy"
    np.save(invalid, np.zeros(1))
    with pytest.raises(SystemExit, match="2"):
        main([str(invalid)])


def test_packer_keeps_paired_scores_aligned_and_drops_identifiers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import pack_scores

    sources = pack_scores.Sources(tmp_path / "archive", tmp_path / "runs")
    fixture = _fixture()
    private_rows: dict[Path, pack_scores.Run] = {}
    for table in TABLES:
        for seed in SEEDS:
            group = table.group(seed)
            labels = fixture[f"{group}_labels"]
            buckets = np.where(fixture[f"{group}_cu"], "codec_unseen_eval", "vocoder_eval")
            for system in table.systems:
                path = sources.predictions(table.number, system, seed)
                key = table.key(system, seed)
                private_rows[path] = pack_scores.Run(
                    np.arange(table.rows),
                    labels,
                    buckets,
                    fixture[f"{key}_scores"],
                    float(fixture[f"{key}_threshold"]),
                )
    assert len(private_rows) == 33
    monkeypatch.setattr(pack_scores, "read_run", private_rows.__getitem__)
    packed = pack_scores.pack(sources, 3246)
    assert packed.keys() == fixture.keys()
    assert all(array.dtype.kind in "buf" for array in packed.values())
    assert not np.array_equal(packed["t2_labels"], fixture["t2_labels"])
    assert replay(packed) == replay(fixture)
    invalid = sources.predictions(2, "m0-aasist", 3411)
    private_rows[invalid].ids[0] += 7
    with pytest.raises(ValueError, match="inconsistent ids"):
        pack_scores.pack(sources, 3246)


def test_export_cli_does_not_overwrite_existing_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import pack_scores

    path = tmp_path / "scores.npz"
    args = ["--archive-root", ".", "--runs-root", ".", "--output", str(path)]
    monkeypatch.setattr(pack_scores, "pack", lambda sources, seed: _fixture())
    with pytest.raises(SystemExit, match="2"):
        pack_scores.main(args)
    assert not path.exists()
    monkeypatch.setattr(pack_scores, "compare", lambda means, reference: True)
    assert pack_scores.main(args) == 0
    with pytest.raises(SystemExit, match="2"):
        pack_scores.main(args)
    with np.load(path, allow_pickle=False) as archive:
        assert replay(archive) == replay(_fixture())
