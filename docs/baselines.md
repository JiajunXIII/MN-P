# Table 2 · Four comparison systems

The four external rows use the same primary test roster as MN-P and M0.
The package provides training from a randomly initialized detector, evaluation of new or
archived weights and [score replay](experiments.md). These are the paper's
protocol-matched implementations. Each uses the same frozen XLS-R-300M encoder,
including the two systems with W2V2 in their names.

| Paper row | `--system` | Encoder states and classifier | Trainable parameters |
| --- | --- | --- | ---: |
| FAD | `fad` | States 0–23, Top-2 routing from state 24, AASIST | 25,822,058 |
| W2V2-AASIST with CSAM | `w2v2-aasist-csam` | State 5, AASIST, corpus-balanced sampling and SAM | 447,242 |
| XLS-R-SLS | `xls-r-sls` | States 1–24, sigmoid layer gates and SLS classifier | 23,050,245 |
| W2V2-Nes2Net | `w2v2-nes2net` | State 5, nested 8 × 8 TDNN and temporal mean | 511,794 |

## Inputs and data preparation

Install the `model` extra as described in [Assets and installation](assets.md).
Provide [the pinned XLS-R files](assets.md#frozen-backbone) under `models/xlsr`
and the mono four-second, 16 kHz WAV tree under `data/fixed_4s_16k`.
No B2 matrix, HTDemucs, trained detector, score archive or private code is needed
for training the four baselines.

If you already have `data/inputs/manifest.csv` from the primary detector experiment,
reuse it. If you only need a baseline manifest, create it from the complete
runtime index once. The split builder checks its digest against the published roster.

```sh
python -m mnp.splits --runtime data/splits/runtime.csv --output data/inputs/manifest.csv
```

For the authors' optional input bundle, use `--manifest assets/inputs/manifest.csv`
in the commands below. See [audio preparation](preparation.md) for rebuilding
only the listed recordings. The manifest contains 50,758 training, 49,678 development
and 39,996 test rows. The primary test set has 22,220 fakes, including 4,444 F07
fakes. The codec-unseen (CU) condition pairs these with 4,444 bona fide examples.
All 39,996 rows are also part of the 190,845-row Table 1 screening test set.

## Evaluate an existing checkpoint

The following command evaluates three FAD heads. Use `--device cpu` when CUDA
is unavailable. Choose a new output directory for every evaluation.

```sh
python -m mnp.baselines evaluate --manifest data/inputs/manifest.csv --audio data/fixed_4s_16k --xlsr models/xlsr --weights assets/baselines/fad-3407.safetensors assets/baselines/fad-3411.safetensors assets/baselines/fad-3417.safetensors --output runs/table2/fad-archive
```

The same evaluation command accepts all 12 comparison heads. The encoder runs
once per batch. Each head keeps its own threshold. Pass files named
`assets/baselines/{system}-{seed}.safetensors` for archive evaluation or
`runs/table2/{system}-{seed}/best.safetensors` for newly trained heads.
The loader checks encoder revision, split digest, model identity, seed and tensor
layout. It rejects duplicate system/seed combinations and diagnostic weights in
a full run.

## Train the detectors

Use these commands only when you intend to **start training**.
This Bash example executes four systems × three seeds. Each process selects
its checkpoint from train/dev data. The test WAVs are read only at evaluation.

```bash
set -e
for system in fad w2v2-aasist-csam xls-r-sls w2v2-nes2net
do
  for seed in 3407 3411 3417
  do
    PYTHONHASHSEED="$seed" python -m mnp.baselines train \
      --system "$system" --seed "$seed" --workers 4 \
      --manifest data/inputs/manifest.csv --audio data/fixed_4s_16k \
      --xlsr models/xlsr --output "runs/table2/$system-$seed"
  done
done
```

For one run in PowerShell, set the interpreter seed before launching Python.

```powershell
$env:PYTHONHASHSEED = "3407"
python -m mnp.baselines train --system fad --seed 3407 --workers 4 --manifest data/inputs/manifest.csv --audio data/fixed_4s_16k --xlsr models/xlsr --output runs/table2/fad-3407
```

These are alternative examples. Existing output folders require `--resume`.
The reference runs used four workers. Omit `--workers` to read files in the
main process. Training with `--smoke` still performs optimization, using
one epoch with 16 train and 16 development examples. Diagnostic checkpoints
are restricted to `evaluate --smoke`, which checks eight test clips and
omits performance metrics.

### Training protocol and recovery

- AdamW uses a learning rate and weight decay of 0.0001, batch size 8,
  ten epochs at most and patience five. Two-logit cross-entropy weights
  each fake by 5,160 / 45,598, each bona fide by 1, and averages over
  the number of rows. Class 1 is fake.
- FAD, SLS and Nes2Net use a permutation seeded with `seed + epoch`,
  starting at epoch 1 and retaining the last partial batch.
- CSAM uses four codec and four vocoder rows per batch. A NumPy
  generator seeded by `seed + 1009 * epoch` reshuffles each exhausted
  pool to complete 6,345 batches. SAM uses radius 0.05. The second
  pass freezes BatchNorm running means and variances. Both passes use
  the same detached encoder outputs.
- `best.safetensors` stores the lowest-development-loss detector and
  that epoch's development EER threshold. An improvement must exceed 1e-8.
  `latest.pt` stores the model, AdamW state, RNG state and batch cursor
  at every 1,000th update and each epoch boundary. To continue, append
  `--resume` to the same command. Keep matching checkpoints, inputs,
  worker count and device type. Use only your own trusted recovery files.
- Local `run.json`, `pip_freeze.txt` and `history.json` preserve settings,
  dependency versions and epoch history. Redistribution needs only the
  selected detector files, subject to the [applicable terms](../NOTICE.md).

## Evaluate all four new systems

This Bash example requires all 12 `best.safetensors` files from the loop.
The explicit list prevents accidental inclusion of MN-P, M0 or diagnostic runs.

```bash
set -e
heads=()
for system in fad w2v2-aasist-csam xls-r-sls w2v2-nes2net
do
  for seed in 3407 3411 3417
  do
    heads+=("runs/table2/$system-$seed/best.safetensors")
  done
done
python -m mnp.baselines evaluate --manifest data/inputs/manifest.csv \
  --audio data/fixed_4s_16k --xlsr models/xlsr \
  --weights "${heads[@]}" --output runs/table2/baselines
```

- `metrics.json` includes the manifest SHA-256, subset counts, thresholds,
  per-seed percentages and three-seed means. Use `per_seed_percent` and
  `three_seed_mean_percent` to read the five metrics. Means are available
  only for complete sets of seeds 3407, 3411 and 3417.
- `predictions.npz` stores row IDs, labels, CU membership and class-1 softmax
  scores keyed by `{system}-{seed}`. Scores and thresholds are fractions.
  Both fake miss rates use the development threshold. Overall EER and CU EER
  each use their own test ROC. Keep these per-example outputs private.

## Architecture and archive provenance

[models.py](../src/mnp/baselines/models.py) implements the detector variants.
State 0 precedes the first Transformer layer. FAD uses four 128-unit ReLU experts
per source and training-only routing noise with scale 0.01. The loss excludes
the routing auxiliary term. Some early CSAM configuration files listed the
generic FAD index range. The actual CSAM encoder call and all three model audits
agree on state 5. SLS gates use independent sigmoid weights, followed by
3 × 3 max pooling and 22,506 inputs to the first dense layer. The two output
logits start at zero. The SLS comparison uses no RawBoost or encoder fine-tuning.
[optimization.py](../src/mnp/baselines/optimization.py) contains the weighting,
domain sampler and SAM perturbation.

For the original method citations, see Wang et al. (ICASSP 2025), Xie et al.
(TASLP 2025), Zhang, Wen and Hu (ACM MM 2024), and Liu et al. (TIFS 2025)
in the [paper](https://arxiv.org/abs/2609.33375). See also the
[SLS reference implementation](https://github.com/QiShanZhang/SLSforASVspoof-2021-DF)
and [third-party notices](../NOTICE.md).

Only maintainers with the original trusted archives need the exporter.
`BASELINE_ROOT` must contain `formal/` and `supplemental_v1/formal/`. Choose
a fresh output directory.

```sh
python tools/pack_baselines.py --runs "$BASELINE_ROOT" --output assets/baselines
python tools/verify_assets.py assets/baselines --manifest assets/baselines/SHA256SUMS.txt
```

The exporter verifies the original checkpoint and development record by
SHA-256, checks model identity, layer selection, parameter count and epoch,
then compares every tensor after conversion. The 12 heads occupy about
599 MB and exclude the encoder and optimizer. The bundle has a local
`SHA256SUMS.txt`. For an existing export, check the [training asset digests](../protocol/training-assets.sha256)
with the asset root and the group selector `--only baselines`. Training starts from the frozen encoder and newly initialized
heads even when the archived files are present.
