# Assemble the three tables from new runs

Use `mnp.collect` after the individual evaluations. It reads CSV and JSON only.
The scores in the authors' archive, the paper's printed values, model weights and
audio are not inputs. The command never starts a training or evaluation job.

## Collect one table or all three

From the project root, point the command at new result files. Use a fresh output
directory for each collection.

```sh
python -m mnp.collect --table1 runs/table1/table1.csv --table2 runs/table2/main/metrics.json runs/table2/baselines/metrics.json --table3 runs/table3/eval/metrics.json --output runs/tables
```

To build only Table 2, omit the other options.

```sh
python -m mnp.collect --table2 runs/table2/main/metrics.json runs/table2/baselines/metrics.json --output runs/table2/report
```

Each option accepts multiple files. For example, an evaluation that ran one
seed at a time can pass all of its `metrics.json` files to the same option.
Each selected table must be complete across the supplied files. Do not pass an
aggregate file again alongside the individual runs it contains.

## Required inputs

| Option | Producer and coverage |
| --- | --- |
| `--table1` | [Screening](screening.md) outputs from `mnp.fit_screening` or `mnp.screening`. Provide one or more `table1.csv` files covering each of the 12 candidate and matrix ID pairs exactly once. Keep each accompanying `run.json` in the same directory. |
| `--table2` | [Main systems](experiments.md) and [external comparisons](baselines.md). Provide the `metrics.json` files from `mnp.evaluate` and `mnp.baselines evaluate` for all eight systems and all three seeds. |
| `--table3` | [Small-split experiments](ablation.md). Provide the `metrics.json` files from `mnp.small evaluate` for M0, MN-S and MN-P at all three seeds. The older, MN-S-only `mnp.ablation` report cannot supply a full table. |

The detector reports must include seeds 3407, 3411 and 3417. The collector
uses `per_seed_percent` and computes arithmetic means before rounding. It ignores
cached means and never pools scores across seeds. AUC, EER and fake miss use
percent units. Source F1 remains a fraction between zero and one.

## Combining reports from different directories

- **Table 1** uses the mode in `run.json`. All batches must use either `fit`
  with the same linear-head settings or `fixed_heads` with the same head bundle.
  Each CSV must cover exactly the candidates listed in its accompanying file.
- **Table 2** reports containing either MN-P system must declare
  `b2_sha256` and a Boolean `recomputed`. All MN-P seeds and both backends
  must share the same digest and flag. For the paper cache, the digest must
  also match the pinned `b2.npy`. A report containing only M0 or external
  baselines needs no B2 fields. To compare two residual caches, collect each
  set in its own output directory.
- **Table 3** uses a different roster per seed. Each model's recorded
  identity must match that seed, system and small-split manifest digest.

## Checks and outputs

The collector rejects diagnostic runs, repeated or missing entries, unexpected
IDs, incorrect split fingerprints, inconsistent row counts, non-finite values
and malformed units. In particular, Table 1 uses 190,845 test observations and
36,486 eligible probe examples. Table 2 uses 39,996 test observations and 4,444
CU fakes. Each Table 3 seed uses 2,000 test observations and 222 CU fakes.
MN-S must keep the same residual source for training, evaluation and all three
seeds. The collector rejects a mixture of online HTDemucs and cached WAVs.
The collector checks that rate values are attainable with the associated class
counts. Keep the original CSV precision and JSON fields. Manually rounded
numbers and legacy summaries without provenance fields may fail these checks.
Input checks apply to reported metadata and rates. They do not independently
verify the model or original audio.

| Result | Meaning |
| --- | --- |
| `tables.md` | Selected tables formatted to three decimal places. |
| `sources.json` | Input modes and SHA-256 values for each CSV, its associated `run.json` and each detector report. The inventory identifies candidates or system–seed pairs without storing input paths. |
| `table1.csv`, `table1_all.csv` | Lowest six pooled EERs and all twelve candidates, in ascending EER order. The candidate ID breaks ties. |
| `table2.csv`, `table3.csv` | Three-seed means in the paper's system order. Table 3 retains the two CU metrics. |
| `table2_by_seed.csv`, `table3_by_seed.csv` | Five individual percentage metrics for every system and seed, including the full-test Table 3 metrics. |

CSV results retain nine decimal places. B2-CB identifies the original-waveform
matrix. B2-XV identifies the cross-view matrix. The second row of the published
Table 1 uses the B2-CB values under the B2-XV label. New tables retain the
candidate's actual matrix name and the order determined by measured EER.

The `sha256` field in each `sources.json` entry covers the original bytes of
the file passed to the command. For Table 1, `run_sha256` covers the adjacent
metadata file. The `settings_sha256` of a fitted run covers the nested
`config.config` object serialized as compact JSON with sorted keys.
To compare two collections, inspect the recorded modes and group memberships
before comparing the reported metrics.
