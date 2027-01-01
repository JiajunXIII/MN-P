# Structural ablation (Table 3)

**For the original MN-S result**, start with [the test-only route](#run-mn-s). The 0.2.2 source helper uses `python tools/evaluate_checkpoints.py --task table3-mns --check-only` for preflight. It checks the 5,888 distinct test pairs. For inference replace `--check-only` with `--device cuda --output runs/mn-s-checkpoint`. No weights from Table 2 are used. The six required ZIPs are in [05-audio](https://huggingface.co/datasets/JiajunX/MN-P-Reproduction/tree/main/05-audio). See the [subset selection](checkpoints.md#audio-selection).

Use [mnp.small](../src/mnp/small/__main__.py) to reconstruct the paired splits,
train **M0, MN-S and MN-P** and run held-out inference. The experiments start
from the same frozen XLS-R-300M backbone and fresh trainable layers.
Neither archived predictions nor any trained detector is required.

Two separate commands support historical comparisons. [Run MN-S](#run-mn-s)
evaluates the three archived sequence checkpoints. The original bounded
M0 and MN-P runs kept the best weights in memory and did not save the six
detectors. Use
`python -m mnp.replay assets/scores/scores.npz` to recompute all three rows
from the archived predictions. The larger Table 2 weights are incompatible.

## Build all three small splits

Install the model extra. The audio extra is needed for resampling or running
HTDemucs. The [runtime roster](../src/mnp/roster.py) has 519,876 entries.
The sampler uses the 519,141 rows that passed the energy checks.
Use `data/splits/runtime.csv` from the [preparation workflow](preparation.md)
or substitute the supplied `assets/splits/runtime.csv`. If your data include
`assets/small/{3407,3411,3417}/`, you can use those folders as inputs
and [check the bundles](#verify-inputs-without-running-a-model) directly.

If only M0 or MN-S is needed, build the manifests without a B2 matrix.
These same lists can identify which original recordings to prepare
when you only want to run Table 3.

```sh
python -m mnp.small build --runtime data/splits/runtime.csv --output data/small-lists
```

The build command above only reads metadata. If you have the roster but no
prepared WAVs, run this Bash loop with the [official corpus layout](preparation.md).
Only the 14,434 distinct clips used across the three seeds are needed.

```bash
for seed in 3407 3411 3417; do
  python -m mnp.prepare --manifest "data/small-lists/$seed/manifest.csv" --audio data/fixed_4s_16k --asvspoof-la raw/LA --codecfake raw/Codecfake
done
```

For each seed, [the sampler](../src/mnp/small/splits.py) draws train, dev and
test in that order using a single NumPy generator. Train and dev each balance
the two corpora within each label. Each of the four groups contributes
500 training and 250 development rows. The sampling order is ASV real,
ASV fake, codec real, then codec fake. The nine test strata start with
ASV real, ASV seen-equivalent fake and ASV unseen fake. They end with
real/fake pairs for seen codec, F07 and ALM, in that order. The first two
strata contribute 223 examples each, the other seven contribute 222 each.
The program validates the
ordered IDs against the original nine split digests and checks the paths
and labels against immutable CSV fingerprints. Table 2 uses a different sampler.

## Prepare pooled and sequence residuals

Choose one way to build `data/small` in a new directory. Each seed gets
`manifest.csv` (train, dev and test in that order), `inputs.json` and
`b2.npy` (5,000 × 127). The three small B2 matrices occupy about 7.62 MB.
M0 uses only the original audio, MN-P uses the original audio and B2, and
MN-S uses the original audio plus its time-aligned no-vocals waveform.
You can skip this section if those inputs are already present.

1. From original WAVs, run HTDemucs once per unique clip. Save its no-vocals
   output for MN-S while extracting pooled features for MN-P.

```sh
python -m mnp.small build --runtime data/splits/runtime.csv --audio data/fixed_4s_16k --demucs models/demucs --save-no-vocals data/no_vocals --output data/small
```

2. If you already have no-vocals WAVs, reuse them for the pooled B2 extraction.

```sh
python -m mnp.small build --runtime data/splits/runtime.csv --no-vocals data/no_vocals --output data/small
```

3. If you have the full Table 1 B2-NV matrix, select the exact rows by ID.
   Regenerated matrices require their matching JSON sidecar. MN-S still
   needs residual WAVs or `--demucs models/demucs`. Do not use the Table 2
   subset of 140,432 rows here.

```sh
python -m mnp.small build --runtime data/splits/runtime.csv --features data/features/b2_demucs_no_vocals_fp_normal.npy --output data/small
```

## Verify inputs without running a model

This step validates all three lists, nine split digests and three B2 matrices.
Add the two audio roots to check all original and residual headers.
No XLS-R, fitting, training or inference is involved.

```sh
python -m mnp.small verify --inputs data/small --audio data/fixed_4s_16k --no-vocals data/no_vocals
```

To check supplied bundles, use `--inputs assets/small`. For lists-only
verification, use `--inputs data/small-lists --system m0` or
`--inputs data/small-lists --system mn-s`. Omit any audio root you do not
want inspected. A JSON null denotes an unchecked set of WAV headers.
The checker validates WAV format, rate, length, channels and subtype.
Use the [audio audit](preparation.md) for sample-level verification.

In the recovered archive all nine split fingerprints matched the original
runs. All 14,434 original and 14,434 no-vocals headers passed the metadata
check. The tests for different seeds can contain the same utterances.

## Train and evaluate all nine runs

These are **manual training commands**. Use them only when ready to start
optimization. Obtain the [frozen XLS-R backbone](assets.md#frozen-backbone).
Run the following from the source root in Bash. The explicit model and seed
arguments allow individual runs in any shell. Each output directory must be
new. For an interruption, repeat the same train command with `--resume`.
Training reads only train and dev waveforms. MN-P fits its transform on the
2,000 training rows for that seed. M0 and MN-S can use the lists-only directory
as `--inputs` when trained separately. If using the supplied inputs, change
both occurrences of `--inputs data/small` to `--inputs assets/small`.

```bash
set -e
for seed in 3407 3411 3417; do
  export PYTHONHASHSEED=$seed
  for system in m0 mn-p mn-s; do
    residual=()
    if [ "$system" = mn-s ]; then residual=(--no-vocals data/no_vocals); fi
    python -m mnp.small train --system "$system" --seed "$seed" --inputs data/small --audio data/fixed_4s_16k --xlsr models/xlsr --output "runs/table3/$system-$seed" "${residual[@]}"
  done
done
python -m mnp.small evaluate --inputs data/small --audio data/fixed_4s_16k --xlsr models/xlsr --no-vocals data/no_vocals --weights runs/table3/*/best.safetensors --output runs/table3-report
```

The optional `train --smoke` flag **does perform training** for one epoch
on 16 training and 16 development examples. These diagnostic weights are
accepted only by `evaluate --smoke`. Use the `verify` command above for
input checks that must avoid optimization. Supply the residual option only
when MN-S is among the requested systems. If no cached residuals are available,
replace `--no-vocals data/no_vocals` with `--demucs models/demucs` in the
training loop and evaluation command. Keep the same source when resuming,
across all three seeds and at evaluation time.

Each training directory contains the best detector, `latest.pt` for
epoch-boundary recovery, `run.json`, `history.json` and `pip_freeze.txt`.
The best detector is `best.safetensors`. The training state records the
optimizer and RNG state, and checks the digest of the best detector at
resume. Keep the same device type, recordings, split and feature files.
The evaluator accepts the new `mn-p-table3-v1` format and rejects original
MN-S or main-table weights. It writes predictions per seed and
`runs/table3-report/metrics.json`. This JSON file includes development
thresholds and the sizes of the full and CU evaluation sets. Rates are
percentages. A three-seed mean appears only for systems with all
three seed results. The test ROC gives CU EER. CU fake miss uses that
system and seed's global development EER threshold.

## Prepare only the archived MN-S test inputs

The three seeds use separately sampled test sets of 2,000 clips each. The
sets share some clips with one another and the main test set. Each seed has
222 bona fide and 222 F07 fake samples in the codec-unseen (CU) subset.

Install the model and audio extras, obtain the original corpora under their
respective terms and follow [Audio preparation](preparation.md). Run the
following command once per seed, substituting `3411` and `3417` for `3407`.
Use the same destination for all three calls. The preparation tool reuses
valid existing WAVs.

```sh
python -m mnp.prepare --manifest assets/ablation/test-3407.csv --audio data/fixed_4s_16k --split test --asvspoof-la PATH_TO_LA --codecfake PATH_TO_CODECFAKE
```

Each `test-<seed>.csv` contains the runtime row ID, relative WAV path, split,
binary label and evaluation bucket. The matching `mn-s-<seed>.safetensors`
contains the trainable head, development threshold, encoder revision and
manifest digest. Keep the original WAVs and residuals outside the code
repository. All six release files are checked against pinned SHA-256 digests.

## Run MN-S

With cached HTDemucs no-vocals WAVs, supply a residual root that mirrors the
relative paths in the audio root. Both inputs are 64,000-sample mono 16 kHz
waveforms. Use the same frozen XLS-R directory as the main experiment.

```sh
python -m mnp.ablation --bundle assets/ablation --audio data/fixed_4s_16k --no-vocals data/no_vocals --xlsr models/xlsr --device cuda --output runs/mn-s.json
```

To regenerate the no-vocals signals in memory, replace `--no-vocals data/no_vocals`
with `--demucs models/demucs` and provide the [pinned HTDemucs model](residual.md).
The output indicates whether residuals were cached or recomputed. Numerical
differences in separation can change individual scores. Use `--device cpu`
for CPU inference, `--seed 3407` to select one seed, or `--smoke` to process
the first four pairs per seed without calculating performance metrics.
Omit `--output` to print JSON only. Choose a new file for each saved run.

| Seed | Development threshold | Archived CU EER (%) | Archived CU fake miss (%) |
| --- | ---: | ---: | ---: |
| 3407 | 0.6400176883 | 21.171 | 68.468 |
| 3411 | 0.2279328704 | 16.667 | 50.000 |
| 3417 | 0.8895309567 | 16.667 | 54.955 |
| Mean | | 18.168 | 57.808 |

The reported mean averages per-seed rates before rounding. Each seed uses
its own development EER threshold for fake miss. CU EER comes from the
test subset's ROC.

A fresh evaluation on an RTX 5060 Ti (PyTorch 2.7.0, CUDA 12.8) used all
6,000 original/residual pairs and the original thresholds. CU EER remained
18.168%. CU fake miss was 57.958%. One fake in seed 3407 crossed the fixed
threshold of 0.640018, scoring 0.638181 instead of the archived 0.640681.
That changed 152 misses out of 222 to 153. The other two seed-level counts
were unchanged. The archived scores remain the reference for table replay.

## Model and provenance

MN-S keeps the temporal dimension of the separated signal. Each residual
produces 397 STFT frames with 44 values per frame, comprising three band
envelopes, four cross-band relations, three temporal deltas, 24 spectral
residual statistics and ten spectral shape descriptors. The MLP projects
each frame to 1,024 dimensions. Linear interpolation with
`align_corners=False` resizes the result to 199 XLS-R tokens.
The two-view gate computes utterance weights from the temporal means
of both streams, then fuses aligned tokens before AASIST classification.

The original runs used 2,000 training, 1,000 development and 2,000 test
examples, batch size 4 and unweighted binary cross-entropy. The model uses
AdamW with learning rate and weight decay of 0.0001, up to 10 epochs and
patience 5. The lowest development loss determines the selected epoch.
There is no CSAM sampling. The new workflow uses PyTorch shuffle, zero
workers and the highest float32 matmul precision. The MN-S archive records
these worker and precision settings. The early M0 and MN-P metadata omit
them, so those two runs follow the corresponding source defaults.
Use `mnp.train` only for the larger Table 2 protocol.

Maintainers can rebuild this bundle from the original, trusted
`formal/` archive using `python tools/pack_ablation.py --formal FORMAL_DIR --output assets/ablation`
with a new output directory. The exporter verifies the original weights,
prediction CSVs and development summaries, checks the row order against
each checkpoint, and tests tensor equality after conversion. The reference
exports were written with safetensors 0.8.0. Each seed has a distinct test
manifest. They contain corpus filenames, so review the relevant terms
before distributing them.
