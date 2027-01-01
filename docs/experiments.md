# Experiments and numerical comparisons

[Paper](https://arxiv.org/abs/2609.33375) · [Reference values](../protocol/reference.csv) · [Representation screening](screening.md) · [Structural ablation](ablation.md)

## Which result does each command reproduce?

| Command | Computation | What is held fixed |
| --- | --- | --- |
| `mnp.screen_replay` | Table 1 EERs and macro-F1 | Binary scores and aggregate source confusion counts |
| `mnp.replay` | ROC curves and thresholded errors from archived scores | Model outputs and development thresholds |
| `mnp.screening` | Two trained linear heads on each of 12 matrices | Features, head parameters and fitted statistics |
| `mnp.evaluate` | Frozen XLS-R and trained detector inference | Test roster, B2 vectors, weights, development thresholds |
| `mnp.train` | Fit a new detector and select a checkpoint | Main split, B2 cache, optimizer settings and frozen XLS-R |
| `mnp.ablation` | MN-S inference on the small test sets | MN-S weights and per-seed split |
| `mnp.features` | Extract the six families, including fitting the B6 projection | Official corpus order, fixed WAVs and external encoders |
| `mnp.fit_screening` | Fit 12 pairs of linear heads on full matrices | Table 1 roster and sampling protocol |
| `mnp.baselines train / evaluate` | Fit or evaluate all four comparison systems | Table 2 roster and encoder |
| `mnp.small build / train / evaluate` | Regenerate each split and fit or evaluate M0, MN-S and MN-P | Table 3 sampling, model and selection rules |
| `mnp.audit` | Verify matrix fingerprints and all compact B2 rows | The three generated rosters |
| `mnp.collect` | Assemble complete tables and per-seed results | New evaluation reports only |

The [offline checkpoint helper](checkpoints.md) runs the original heads and writes separate reports for all available systems. No new training is required.

The [four baselines](baselines.md) have separate training, evaluation and checkpoint
conversion code. [Small-split M0 and MN-P](ablation.md) have full training code
and their original prediction files. The six original checkpoints were never saved
by that protocol. Train new detectors to evaluate those rows from waveforms.
The [manual checklist](../README.md#manual-run-plan) covers all systems and seeds.

## Table 2 protocol

| Split | Real | Fake | Total |
| --- | ---: | ---: | ---: |
| Train | 5,160 | 45,598 | 50,758 |
| Development | 5,086 | 44,592 | 49,678 |
| Primary test | 17,776 | 22,220 | 39,996 |
| Codec-unseen subset of primary test | 4,444 | 4,444 | 8,888 |

Training and development match corpus counts **within each label**. Fake is the positive class. The model uses weighted binary cross-entropy with logits and `pos_weight = 5160 / 45598`. No CSAM or weighted sampling is used for the four main systems. The test buckets are vocoder (13,332), seen codec (8,888), unseen codec (8,888) and ALM (8,888). The CU subset pairs F07 fakes with bona fide controls. Table 1 has a different roster and CU definition.

1. Read a four-second, mono 16 kHz waveform as float32. Feed it directly to frozen XLS-R-300M without an additional processor normalization.
2. Select hidden states 1, 3, 5, 7, 9, 12, 15, 18, 21 and 24. Each of the 199 positions has 1,024 channels. Four experts per layer use a 128-dimensional GELU hidden layer. Layer 24 drives global Top-2 routing over 40 experts. Routing noise is active only while training.
3. For MN-P, standardize the raw 127-dimensional pooled residual. The historical input is finite. The loader rejects non-finite values before fitting. Means and population standard deviations use float64 reductions on train only, followed by float32 storage. Scales below 1e-6 become 1. The frozen statistics accompany each MN-P checkpoint.
4. Project B2 through 127 → 256 → 1,024 with GELU and layer normalization. A dense two-way gate takes the mean speech token and pooled view, then broadcasts one weight pair over time. The backend outputs one logit. M0 sends the fused speech sequence directly to its backend.

### Fit and resume

Build the frozen split from the ordered index and the full B2-NV matrix.
With a regenerated matrix, add `--recomputed` to both MN-P commands. The
following example uses the archived matrix and **starts training**.
Set `PYTHONHASHSEED=3407` before launching Python.

```sh
python -m mnp.splits --runtime data/splits/runtime.csv --features data/features/b2_demucs_no_vocals_fp_normal.npy --output data/inputs/manifest.csv
python -m mnp.train --system mn-p-aasist --seed 3407 --inputs data/inputs --audio data/fixed_4s_16k --xlsr models/xlsr --output runs/table2/mn-p-aasist-3407
python -m mnp.evaluate --inputs data/inputs --audio data/fixed_4s_16k --xlsr models/xlsr --weights runs/table2/mn-p-aasist-3407/best.safetensors --output runs/table2/check-3407
```

M0 needs the manifest alone. Supply `--manifest data/inputs/manifest.csv` in
place of `--inputs data/inputs` and choose `m0-aasist` or `m0-nes2net`.
The two pooled systems are `mn-p-aasist` and `mn-p-nes2net`. Train once per
seed, then evaluate all twelve heads in a single call or combine separate
reports with [the collector](collect.md). A training `--smoke` run performs
real parameter updates on a diagnostic subset. It cannot supply paper results.

Full runs use AdamW, batch size 8, learning rate and weight decay 0.0001, at most 10 epochs, and patience 5. Each epoch uses a fresh NumPy permutation seeded with the run seed plus the one-based epoch index. The last partial batch is retained. Model selection uses the lowest development loss, with improvement tolerance 1e-8.

- `best.safetensors` contains the detector and the threshold from the selected development epoch. Use this file with `--weights`.
- `latest.pt` contains local optimizer, model and RNG state for recovery at an epoch boundary. Restart with the same command plus `--resume`. Keep the same configuration, input files, device and worker count. Resume only from trusted local states. If interrupted during checkpoint publication, keep `best.pending.safetensors` beside `latest.pt` so the digest check can complete the update.
- `history.json`, `run.json` and `pip_freeze.txt` document the run. Keep the run folder private. The release converters exclude these files.

### Local residual rebuild

For direct comparison use the fixed B2 cache. To make a new cache from all three local WAV splits, run the following command. It accepts the published manifest and records its own feature digest. Add `--resume` after an interrupted batch.

```sh
python -m mnp.extract --manifest assets/inputs/manifest.csv --audio data/fixed_4s_16k --demucs models/demucs --output data/recomputed --batch-size 4
```

Pass `--inputs data/recomputed --recomputed` to training or evaluation. Original checkpoints retain their original normalization statistics. Newly trained checkpoints use the new train features. The original inputs remain unchanged. Separation and feature extraction introduce hardware-dependent differences. See [Residual extraction](residual.md).

## Metrics and paper corrections

Higher scores indicate fake. AUC uses the trapezoidal ROC area. Equal scores move together. EER takes the first point minimizing the absolute difference of false-positive and false-negative rates, then averages those rates. Fake miss counts positive examples scoring strictly below the **development** EER threshold, including for CU. Report arithmetic means of the three seed-level metrics in percent. Do not pool scores across seeds.

The reference file keeps published values and archived replay results side by side. The evaluation code does not adjust a result to match printed numbers.

| Table | Quantity | Paper | Archive |
| --- | --- | ---: | ---: |
| 1 | B2-CB Source F1, printed as B2-XV | 0.656 | 0.655 |
| 2 | M0-AASIST fake miss (%) | 14.702 | 14.701 |
| 2 | FAD fake miss (%) | 14.876 | 14.875 |
| 3 | M0 CU EER (%) | 34.830 | 34.835 |

**The B2-XV label in the Table 1 shortlist requires correction.** The 13.448% pooled and 21.935% CU values belong to `b2_crossband` (B2-CB, original waveform). The cross-view relation matrix has 39.284% pooled EER and 12.894% CU EER. Both candidates are retained in [the full screening results](screening.md).

Table 3 uses a separate bounded sampling run for each seed. Some samples also appear in the Table 2 test set. The 2,000-row test sets overlap the main test set by 816, 790 and 799 rows for seeds 3407, 3411 and 3417 respectively. The split is separately sampled, so it should not be described as disjoint from the main experiment.

## Independent checkpoint check

The 0.2.0 evaluators ran on Windows with an RTX 5060 Ti, Python 3.10.15,
PyTorch 2.7.0+cu128, Transformers 4.57.1 and NumPy 1.26.4. The 0.2.2
source package provides a [checkpoint helper](checkpoints.md) around the same
model and evaluation code. Its preflight was checked against a clean local
copy of the author inputs. The full checkpoint measurements below predate
the helper. No end-to-end training run is claimed.

All 24 Table 2 heads were evaluated on 39,996 test clips using their original
development thresholds. MN-P used the archived B2 vectors. All values are
three-seed means in percent. See [the complete reference CSV](../protocol/checkpoint_results.csv)
for printed values, archived arithmetic and reevaluated values.

| System | AUC | EER | Fake miss | CU EER | CU fake miss |
| --- | ---: | ---: | ---: | ---: | ---: |
| MN-P-AASIST | 99.638 | 2.745 | 6.883 | 6.136 | 27.865 |
| MN-P-Nes2Net | 99.583 | 2.927 | 9.068 | 6.698 | 40.189 |
| M0-AASIST | 98.118 | 7.004 | 14.707 | 18.624 | 68.737 |
| M0-Nes2Net | 98.630 | 5.864 | 14.491 | 15.647 | 68.054 |
| FAD | 98.507 | 6.259 | 14.886 | 16.554 | 70.057 |
| W2V2-AASIST with CSAM | 98.647 | 5.987 | 15.447 | 15.692 | 74.332 |
| XLS-R-SLS | 96.068 | 10.714 | 18.228 | 28.180 | 79.283 |
| W2V2-Nes2Net | 98.389 | 6.570 | 15.758 | 17.589 | 72.120 |

Across the 959,904 detector–utterance pairs, 69 decisions differed from
the archived results. The ordering of the eight systems was unchanged
for all five metrics. The largest absolute shift in overall EER was
0.012564 percentage points. The largest shift in CU EER was 0.015002
percentage points.

For all 69 changed pairs, the corresponding input batches were compared
using both the research implementation and the released models on the
same GPU. Their logits and decisions agreed on those 552 pairs. These
checks do not identify a single cause for the cross-machine differences.

For Table 1, all 36 fixed-head CUDA measurements agreed with the archived
ranking to nine decimal places. For the Table 3 MN-S checkpoints, the
three-seed CU EER was 18.168% and CU fake miss was 57.958%. One additional
fake was missed at the archived development threshold. See [the ablation
comparison](ablation.md#run-mn-s).

The reference CSV has 82 rows, including all twelve Table 1 candidates.
Only six candidates were printed. Blank checkpoint results refer to the
four metrics for the two small-split systems whose historical weights
were never saved. The score replay checks those four values as well.
