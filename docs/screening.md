# Representation screening (Table 1)

Six representation families yield **twelve candidates**. Each candidate gets a
binary readout for pooled and codec-unseen EER, plus a separate source probe
for closed-set macro-F1. The shortlist contains the six lowest pooled EERs.
The CU result motivated the choice of B2-NV for fusion.
In the archive, B6 is strongest overall (4.843%) and B2-NV has the lowest CU
EER (8.619%). B2-NV is the input to the pooled branch in Tables 2 and 3.

B6 is a 256-D screening representation. The main systems use the ten-layer
XLS-R token encoder and MoEF directly. Only B2-NV is reused as an input
matrix. B2-NV has the lowest source F1 among the six printed candidates.
Several of the remaining six have lower source F1. Every Table 2 test clip
also belongs to the Table 1 test set. F07 never enters training or development.
The overlap matters when interpreting CU performance after view selection.

## Fit new readouts

Start from the [corpus index](preparation.md) and [twelve matrices](features.md).
You may also use the archived matrices listed in
[matrices.sha256](../protocol/matrices.sha256). The following command **starts
training** on the retained 273,027 train rows. It requires no saved classifiers,
scores or confusion counts. The Table 1 seed is 3407.

```sh
python -m mnp.fit_screening --runtime data/splits/runtime.csv --features data/features --device cuda --output runs/table1
```

The run writes one head pair and a JSON history per candidate. Once all twelve
finish, it also writes `screening.safetensors` and the sorted `table1.csv`.
Keep `run.json` beside that CSV for [collection](collect.md). To repeat the same
command after an interruption, append `--resume`. It reuses only completed
candidate pairs matching the matrix digest, protocol and device. The unfinished
pair starts again. Use `--spaces B2-NV B6` in a new directory to select candidates.
A partial run alone cannot produce the paper shortlist.

For new matrices, keep the matching JSON sidecars. The [matrix loader](../src/mnp/matrices.py)
checks the extraction status, runtime fingerprint, dimensions and SHA-256.
Both fresh and archived heads must match the exact test row IDs, binary labels,
CU membership and source classes. Subsets are drawn in 519,141-row normal order.

## Replay with NumPy only

```sh
python -m mnp.screen_replay assets/scores/screening.npz
```

This file contains permuted binary test scores, binary labels, CU membership and one 12 × 12
source confusion matrix per candidate. The binary scores come from the archived prediction
files. The confusion counts were recomputed with the original linear source heads. All 36 metrics
were checked against the archived ranking before export. No utterance IDs, audio paths or
individual source predictions are included. The larger feature matrices are only needed for
rerunning the heads.

## Evaluate fixed readouts

Install the `model` extra from the repository root. Provide the external bundle and the
12 NumPy files listed below. The command writes CSV to standard output, ordered by pooled EER.

```sh
python -m pip install -e ".[model]"
python -m mnp.screening --bundle assets/screening/screening.safetensors --features data/features --device cuda --output runs/table1-fixed
```

Use `--device cpu` on a CPU-only host. The program checks each matrix's SHA-256 digest before
reading its rows. Put each `<name>.npy` directly under the feature root or in a subdirectory named
`<name>`. An archive layout of `features_*/<name>/<name>.npy` also works. Keep only one match per
name under the selected root. The matrices contain 519,141 rows each and total 3,858,257,448 bytes.
Keep them outside Git. The detector's smaller `b2.npy` covers only a subset of these rows.

## Results and correction

**The manuscript's second row labelled B2-XV corresponds to B2-CB.** The archived feature
matrix is the 324-dimensional original-waveform cross-band representation. The actual
cross-view representation uses 27 dimensions and ranks tenth. The B2-CB source F1 is
0.655479829, which rounds directly to 0.655. The manuscript reports 0.656.
The table below uses the archived feature names. The first six candidates form the reported shortlist.

| Candidate | Matrix name (add `.npy`) | Dim. | EER (%) | CU EER (%) | Source F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| B6 | b6_xlsr_hierarchical_pca256 | 256 | 4.843 | 9.291 | 0.726 |
| B2-CB | b2_crossband | 324 | 13.448 | 21.935 | 0.655 |
| B2-NV | b2_demucs_no_vocals_fp_normal | 127 | 13.859 | 8.619 | 0.539 |
| B2-V | b2_demucs_vocals_fp_normal | 127 | 25.999 | 41.201 | 0.588 |
| B3 | b3_phase_groupdelay | 200 | 26.766 | 34.606 | 0.628 |
| B1 | b1_lfcc | 120 | 26.956 | 34.204 | 0.620 |
| B4 | b4_sourcefilter | 189 | 30.946 | 47.907 | 0.571 |
| B4-V | b4_demucs_vocals_sourcefilter_normal | 189 | 31.964 | 48.942 | 0.522 |
| B4-XV | b4_demucs_relation_sourcefilter_normal | 38 | 36.121 | 32.201 | 0.378 |
| B2-XV | b2_demucs_relation_fp_normal | 27 | 39.284 | 12.894 | 0.324 |
| B4-NV | b4_demucs_no_vocals_sourcefilter_normal | 189 | 39.428 | 49.820 | 0.377 |
| B5 | b5_encodec_x_codecresidual | 72 | 42.793 | 49.213 | 0.474 |

In the earlier fixed-head check with PyTorch 2.7.0, CUDA 12.8 and NumPy 1.26.4, all 36 values from
the GPU matched the original experiment CSV to within `1e-15` on the 0–1 scale. CPU inference
moved B6 pooled EER from 4.842921324% to 4.841864733%. Small differences in floating-point
scores near an empirical ROC crossing can change the selected step.

## What the metrics measure

- **Pooled EER** uses all 190,845 screening test utterances, including 143,523 fakes. The model
  projects standardized features in batches of 4,096, moves logits to the CPU, then applies
  sigmoid in float32. EER is the mean of FNR and FPR at the first ROC point minimizing their
  absolute difference. Ties move together.
- **CU EER** uses 44,159 F07 fakes and 4,444 bona fide examples. The main detector experiment
  uses a separate 8,888-example CU subset.
- **Source F1** uses 36,486 fakes from F01–F06, A16 and A19. The probe has 12 outputs in
  A01–A06, F01–F06 order. A16 maps to A04 and A19 to A06 for this probe only. The macro average
  includes the union of observed and predicted classes. A predicted class absent from the
  targets contributes zero.

## Original training protocol

The training and development splits contain 273,027 and 55,269 rows. Training-set statistics
provide per-column NaN replacement, centering and scaling for both heads. Training used seed
3407, AdamW, learning rate 0.001, weight decay 0.0001, up to 30 epochs and patience 5.
The best checkpoint minimizes development loss.

Both heads used the grouped CSAM sampler. Each binary batch contains 1,024 examples per
corpus and label combination. Its BCE positive weight is 37,950 / 235,077. The source probe
uses the 235,077 training fakes, with 342 examples from each of A01–A04 and 341 from each
remaining class per batch. The cross-entropy weight of each class is 235,077 divided by
12 times its training count. Exhausted groups are reshuffled as needed. This yields 67 binary
and 58 source batches per epoch. Use `mnp.fit_screening` to fit these heads, `mnp.screening` to reuse them and
`mnp.features` to regenerate the inputs.

## Rebuild the bundle from trusted author archives

The exporter reads the original runtime index, per-space models, class maps, run settings and
ranking CSV. Only maintainers with those archives need this command.

```sh
python tools/pack_screening.py --runtime-index "$RUNTIME_INDEX" --runs "$SCREENING_RUN" --features "$FEATURE_ROOT" --output assets/screening/screening.safetensors --device cuda
python tools/pack_screening_scores.py --bundle assets/screening/screening.safetensors --runs "$SCREENING_RUN" --features "$FEATURE_ROOT" --output assets/scores/screening.npz
```

The exporter checks the original index digest and the 36 metrics before writing to a new path.
The bundle contains only test row positions, binary labels, CU flags, closed-set class IDs,
training statistics, linear weights and matrix digests. Row positions can be linked back to
the private runtime index by anyone who holds it. Review redistribution terms separately
for the external features, labels and trained weights.
