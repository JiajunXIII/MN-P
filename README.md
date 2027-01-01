**English** · [简体中文](README.zh-CN.md)

# MN-P · Speech deepfake detection under codec shift

[Paper](https://arxiv.org/abs/2609.33375) · [Model weights](https://huggingface.co/JiajunX/MN-P) · [Dataset and audio](https://huggingface.co/datasets/JiajunX/MN-P-Reproduction) · [Paper-to-code map](docs/paper-map.md) · [File tree](#repository-map)

MN-P combines frozen XLS-R speech features with 127 statistics from the no-vocals signal. MN-P-AASIST achieved **2.744% overall EER** and **6.136% unseen-codec (CU) EER** across three seeds in Table 2.

**Start with the saved checkpoints.** The Model and Dataset repositories supply the weights, original matrices, test lists and eight audio archives. No training, PCA fitting or new separation is needed. This route covers Tables 1 and 2 and the MN-S row of Table 3. Six historical Table 3 M0 and MN-P checkpoints were never saved. [Replay scores](#replay-archived-scores) to check those two rows.

**Access and use.** These links and commands target the 0.2.2 release. Use them once the repositories are published and you have the required access. Read the [data terms](#research-use-copyright-and-contact) before downloading. All data are for non-commercial academic research and paper reproduction only.

## Evaluate checkpoints

### 1. Get the code and install the environment

```sh
git clone https://github.com/JiajunXIII/MN-P.git
cd MN-P
uv venv --seed --python 3.10
```

Activate the new environment with `source .venv/bin/activate` in Bash or `.\.venv\Scripts\Activate.ps1` in PowerShell. Use Python 3.10–3.12. The example targets CUDA 12.8. For CPU use a compatible [PyTorch build](https://pytorch.org/get-started/locally/) and replace `--device cuda` with `--device cpu`.

```sh
uv pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install -e ".[model]" "huggingface_hub[cli]>=0.34,<1"
uv pip check
```

### 2. Download weights, features and processed test audio

Use the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli). Run `hf auth login` first if access requires an account. Keep the three downloads in separate directories. The first two include 9.872 GB of MN-P files. The last command obtains two files from the pinned upstream encoder. Allow about 25 GB for downloads and assembled inputs, plus the Python environment and outputs.

```sh
hf download JiajunX/MN-P --repo-type model --local-dir downloads/model
hf download JiajunX/MN-P-Reproduction --repo-type dataset --local-dir downloads/dataset
hf download facebook/wav2vec2-xls-r-300m config.json pytorch_model.bin --revision 1a640f32ac3e39899438a2931f9924c02f080a54 --local-dir models/xlsr
```

| Package | Contents | Payload |
| --- | --- | ---: |
| `01-model` | 24 Table 2 detectors and 3 MN-S detectors | 1.282 GB |
| `02-scores` | Historical scores and source confusion counts | 11.73 MB |
| `03-evaluation` | 12 matrices, 24 linear heads in one bundle, B2 and test lists | 3.940 GB |
| `04-training` | Ordered index, exclusions and small-split inputs | 57.71 MB |
| `05-audio` | 8 ZIPs with 43,538 test originals and 5,888 no-vocals WAVs | 4.581 GB |

Only interested in the main result? [Selective downloads](docs/checkpoints.md#selective-downloads) skip the other checkpoints and the twelve full matrices.

### 3. Verify and extract

```sh
python tools/prepare_release.py --model-dir downloads/model --dataset-dir downloads/dataset --root .
python tools/evaluate_checkpoints.py --task all --check-only
```

The [preparation tool](tools/prepare_release.py) checks the [Model](protocol/hf-model.sha256) and [Dataset](protocol/hf-dataset.sha256) SHA-256 manifests. It extracts the eight archives and validates every WAV, restores `assets/` and `data/`, reuses identical files and stops on conflicting files. It never trains a model. The second command checks that all evaluation inputs and the encoder are present. See the [assembled layout](docs/checkpoints.md#assembled-layout).

### 4. Run the saved models

```sh
python tools/evaluate_checkpoints.py --task all --device cuda --output runs/checkpoints
```

Open `runs/checkpoints/tables/tables.md` for Tables 1 and 2 and `runs/checkpoints/mn-s.json` for Table 3 MN-S. Each run needs a fresh output directory. For just the three MN-P-AASIST checkpoints, use this alternative.

```sh
python tools/evaluate_checkpoints.py --task mn-p-aasist --device cuda --output runs/mn-p-aasist
```

The main result is saved in `runs/mn-p-aasist/main/metrics.json`. The paper used 39,996 test utterances, with 8,888 in CU. Values are means of the three seed metrics (3407, 3411, 3417), computed before rounding. Small floating-point differences can affect decisions near the development threshold.

| MN-P-AASIST (%) | AUC | EER | Fake miss | CU EER | CU fake miss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Paper | 99.638 | 2.744 | 6.890 | 6.136 | 27.903 |
| [Checkpoint evaluation](docs/experiments.md#independent-checkpoint-check) | 99.638 | 2.745 | 6.883 | 6.136 | 27.865 |

Other tasks are `table1`, `table2` and `table3-mns`. See the [task checklist](docs/checkpoints.md) and [results by metric](protocol/checkpoint_results.csv). The two helpers ship in the source checkout, ZIP and sdist. For a standalone wheel see [individual commands](docs/checkpoints.md#individual-evaluators).

## Replay archived scores

After step 3 the two score files are ready. These NumPy commands reproduce the historical arithmetic for Tables 1–3 without model inference. See [the scores-only download](docs/checkpoints.md#selective-downloads) for the 11.73 MB route.

```sh
python -m mnp.screen_replay assets/scores/screening.npz
python -m mnp.replay assets/scores/scores.npz --by-seed
```

The second published Table 1 row labelled B2-XV uses B2-CB values (13.448% pooled, 21.935% CU). The actual B2-XV scores are 39.284% and 12.894%. See the [complete ranking](docs/screening.md#results-and-correction).

## Environment

The [Windows verification snapshot](protocol/windows-py310-cu128.txt) and [original training environment](docs/assets.md#environment) document the versions. The full [requirements.txt](requirements.txt) is needed for fresh audio processing and extraction. The checkpoint route above only requires the model extra.

## Manual run plan

### Optional route from the original datasets

1. Download `LA.zip` from the [ASVspoof 2019 database](https://datashare.ed.ac.uk/handle/10283/3336). Extract the `LA` directory under `raw/`. Keep the three CM protocols and the train, dev and eval FLAC directories.
2. Follow the [Codecfake release index](https://github.com/xieyuankun/Codecfake). Download [labels and training part 1](https://zenodo.org/records/13838106), [part 2](https://zenodo.org/records/13841652), [part 3](https://zenodo.org/records/13853860), [development](https://zenodo.org/records/13841216), [C1–C6 and A1–A2](https://zenodo.org/records/13838823) and [C7](https://zenodo.org/records/11125029). The English protocol excludes A3.
3. Keep all volumes for each split together. Use a split-ZIP extractor such as 7-Zip. Open `train_split.zip` with `.z01` through `.z16` present, and `dev_split.zip` with `.z01` and `.z02` present. Extract the label archive and the individual test ZIPs. Arrange the files directly under `raw/Codecfake/label/`, `train/`, `dev/` and `test/{C1…C7,A1,A2}/`. Keep original filenames and the order of each protocol. Avoid an extra directory level.

See [the directory tree](docs/preparation.md#prepare-from-original-corpora). For data preparation alone run the commands below in a fresh `rebuild/` tree. The last command checks labels, prepares WAVs and builds the ordered roster. It does not train a model.

```sh
uv pip install -r requirements.txt
python tools/verify_assets.py raw --manifest protocol/labels.sha256
python -m mnp.build_runtime --asvspoof-la raw/LA --codecfake raw/Codecfake --audio rebuild/fixed_4s_16k --output rebuild/splits/runtime.csv --workers 4
```

To plan the entire raw-to-tables experiment, install the full dependencies above and get [HTDemucs, EnCodec and XLS-R](docs/features.md#files-and-dependencies). The command below writes Markdown only. If you have already run the preprocessing command above, start at the second step of that plan. Otherwise follow it from the first step. Feature extraction includes fitting B6 on 273,410 pre-filter training rows. Subsequent steps **train** the Table 1 heads, 24 Table 2 detectors and 9 Table 3 models. The test-only audio in `05-audio` cannot replace the 519,876 original input clips.

```sh
python -m mnp.recipe --start raw --data rebuild --runs runs/rebuild --output private/plan-raw.md
```

The [preparation](docs/preparation.md), [feature](docs/features.md), [screening](docs/screening.md), [main experiment](docs/experiments.md), [baseline](docs/baselines.md), [ablation](docs/ablation.md) and [collection](docs/collect.md) guides document each stage. Full retraining has not been rerun for this release.

## Research use, copyright and contact

All data in the MN-P release are intended **only for non-commercial academic research and reproduction of the paper’s experiments**. Rights in the original recordings and annotations remain with their respective rights holders. Users must comply with the terms of each source dataset. This statement does not change the upstream terms or claim that permission to redistribute processed material has been obtained.

- **ASVspoof 2019 LA.** J. Yamagishi et al., [ASVspoof 2019 Challenge database](https://doi.org/10.7488/ds/2555), University of Edinburgh, 2019. See M. Todisco et al., [ASVspoof 2019: Future Horizons in Spoofed and Fake Audio Detection](https://doi.org/10.21437/Interspeech.2019-2249), Interspeech 2019. The [Open Data Commons Attribution License](https://datashare.ed.ac.uk/server/api/core/bitstreams/60c7de6d-37d3-45c1-b52e-9f18b0338e47/content) addresses database rights. Individual recordings may carry separate rights.
- **Codecfake.** Y. Xie et al., [The Codecfake Dataset and Countermeasures for the Universally Detection of Deepfake Audio](https://doi.org/10.1109/TASLPRO.2025.3525966), IEEE TASLP 33, 386–400, 2025. The [official dataset release](https://zenodo.org/records/13838106) specifies [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). It requires attribution and non-commercial use and restricts sharing adapted material. Do not assume that this license permits redistribution of transformed recordings or separated stems.

The audio comes from these two public corpora. MN-P converts it to mono, resamples as needed to 16 kHz, crops or repeats to four seconds and stores PCM16 WAVs. HTDemucs separation produces additional no-vocals waveforms for MN-S. The test package includes both processed recordings and those residuals.

Rights holders who believe material infringes their rights should contact **Jiajun Xu (primary contact)** at [jiajunx.cv@gmail.com](mailto:jiajunx.cv@gmail.com) with the affected files and supporting information. We will promptly investigate and remove the relevant material where appropriate. This review and removal procedure does not establish redistribution permission.

## Repository map

This tree covers the GitHub source. Downloaded and generated inputs stay outside version control.

```text
MN-P/
├── README.md                           # English guide and commands
├── README.zh-CN.md                     # Chinese guide and commands
├── requirements.txt                    # Install detector, audio and feature dependencies
├── pyproject.toml                      # Package, Python versions, extras and CLI
├── MANIFEST.in                         # Files included in the source distribution
├── CITATION.cff                        # Software and paper citation metadata
├── LICENSE                             # MIT + NO CLAUDE 1.0 for original work
├── NOTICE.md                           # Third-party credits and data rights
├── .gitattributes                      # Line endings and binary file handling
├── .gitignore                          # Exclude local data, models and runs
├── src/mnp/
│   ├── __init__.py                     # Package entry without eager GPU imports
│   ├── __main__.py                     # Dispatch python -m mnp to the CLI
│   ├── aasist.py                       # Graph attention, pooling and AASIST backend
│   ├── ablation.py                     # Table 3 MN-S frame alignment and inference
│   ├── audit.py                        # Check full matrices against both detector splits
│   ├── build_runtime.py                # Build full roster from labels, WAVs or raw data
│   ├── checkpoint_io.py                # Commit best weights and recovery state together
│   ├── cli.py                          # Score one recording or manifest row
│   ├── collect.py                      # Validate fresh metrics and assemble all tables
│   ├── data.py                         # Read the split and fit train-only B2 scaling
│   ├── evaluate.py                     # Evaluate Table 2 main systems across seeds
│   ├── extract.py                      # Build and resume a local B2 cache
│   ├── fit_screening.py                # Fit paired binary and source heads for Table 1
│   ├── matrices.py                     # Check matrix hashes, order and extraction status
│   ├── metrics.py                      # Empirical ROC, EER, AUC and fake miss
│   ├── model.py                        # MoEF, CrossViewGate and MN-P/M0 assembly
│   ├── nes2net.py                      # Nested TDNN and Nes2Net classifier
│   ├── prepare.py                      # Prepare WAVs and verify split PCM digests
│   ├── protocol.py                     # Seeds, system IDs, dimensions and fingerprints
│   ├── readout.py                      # Train-only imputation, CSAM and linear classifiers
│   ├── recipe.py                       # Write a manual run plan without executing it
│   ├── replay.py                       # Replay Tables 2–3 and check references
│   ├── residual.py                     # Pool residual spectra into 127 B2 features
│   ├── roster.py                       # Map pre-filter source rows to retained row IDs
│   ├── run_info.py                     # Seeds, environment snapshots and run metadata
│   ├── screen_replay.py                # Table 1 from scores and confusion counts
│   ├── screening.py                    # Apply fixed readouts to all 12 matrices
│   ├── separation.py                   # Fix clip length and isolate no-vocals audio
│   ├── splits.py                       # Select the matched Table 2 roster and B2 cache
│   ├── train.py                        # Train and resume Table 2 M0 and MN-P
│   ├── weights.py                      # Load frozen XLS-R and detector checkpoints
│   ├── baselines/
│   │   ├── __init__.py                 # Table 2 comparison package
│   │   ├── __main__.py                 # Baseline train and evaluate commands
│   │   ├── checkpoint.py               # Two-logit weights and batch recovery
│   │   ├── evaluation.py               # Shared encoder pass and per-seed metrics
│   │   ├── models.py                   # FAD, CSAM, SLS and Nes2Net encoder views
│   │   ├── optimization.py             # Weighted CE, domain sampler and SAM
│   │   └── training.py                 # Baseline updates, validation and early stopping
│   ├── features/
│   │   ├── __init__.py                 # Waveform feature package
│   │   ├── __main__.py                 # Configure extraction or check inputs only
│   │   ├── acoustics.py                # B1 LFCC and B3 phase and group delay
│   │   ├── codec.py                    # B5 EnCodec codebook and residual statistics
│   │   ├── crossband.py                # B2 original cross-band and cross-view descriptors
│   │   ├── hierarchy.py                # B6 XLS-R layer banks, scaling and PCA-256
│   │   ├── pipeline.py                 # Run the six families in the required row order
│   │   ├── stems.py                    # Save and verify no-vocals WAVs for MN-S
│   │   ├── storage.py                  # Matrix writes, metadata and progress digests
│   │   └── world.py                    # B4 WORLD and source–filter relations
│   └── small/
│       ├── __init__.py                 # Table 3 ablation package
│       ├── __main__.py                 # Build, verify, train or evaluate Table 3
│       ├── batches.py                  # Waveforms, frame residuals and pooled inputs
│       ├── build.py                    # Select B2 rows or rebuild from residual audio
│       ├── evaluation.py               # Score newly trained M0, MN-S and MN-P
│       ├── splits.py                   # Per-seed quotas, lists and integrity checks
│       ├── states.py                   # Small-split model selection and checkpoint I/O
│       ├── training.py                 # Table 3 optimization and checkpoint selection
│       └── verify.py                   # Check split counts, feature digests and WAV headers
├── docs/
│   ├── ablation.md                     # Table 3 splits, training and MN-S archive
│   ├── assets.md                       # Installation, downloads and checksums
│   ├── baselines.md                    # Table 2 comparison protocols and commands
│   ├── checkpoints.md                  # Checkpoint inputs, audio subsets and per-table commands
│   ├── collect.md                      # Inputs and outputs of the table collector
│   ├── experiments.md                  # Main models, training and numerical comparisons
│   ├── features.md                     # Extract B1–B6, retain stems and fit B6 PCA
│   ├── paper-map.md                    # English paper-to-code checklist
│   ├── paper-map.zh-CN.md              # Chinese paper-to-code checklist
│   ├── preparation.md                  # Raw and fixed WAV routes, roster and energy filter
│   ├── residual.md                     # HTDemucs settings and B2 feature blocks
│   └── screening.md                    # Fit and score the 12 pairs of linear heads
├── protocol/
│   ├── assets.sha256                   # SHA-256 for 24 external files
│   ├── checkpoint_results.csv          # Published, archived and checkpoint evaluation metrics
│   ├── hf-dataset.sha256               # Pinned Dataset payloads and waveform digest list
│   ├── hf-model.sha256                 # Pinned paths and SHA-256 for the 27 Hub heads
│   ├── labels.sha256                   # Exact bytes of 14 official protocol and label files
│   ├── matrices.sha256                 # Hashes of the 12 archived full feature matrices
│   ├── reference.csv                   # Printed and archived values for Tables 2–3
│   ├── training-assets.sha256          # 23 files for splits, baselines and ablation
│   └── windows-py310-cu128.txt         # Windows verification environment snapshot
├── tests/
│   ├── conftest.py                     # Keep fitting and parameter updates opt-in
│   ├── test_ablation.py                # MN-S shapes, forward pass and integrity
│   ├── test_assets.py                  # Missing, corrupt and unsafe asset paths
│   ├── test_audit.py                   # Row swaps and inconsistent matrix digests
│   ├── test_baselines.py               # Baseline views, sampling and recovery
│   ├── test_build_runtime.py           # Official order, eligibility and audio routes
│   ├── test_checkpoint_entry.py        # Check offline dispatch and preflight without running models
│   ├── test_checkpoint_io.py           # Interrupted publication and stale weights
│   ├── test_checkpoint.py              # Isolate smoke runs and detect a swapped best
│   ├── test_collect.py                 # Report completeness, provenance and units
│   ├── test_features_storage.py        # Feature progress, PCA and stem integrity
│   ├── test_features.py                # Per-family output shapes and numerical checks
│   ├── test_handoff.py                 # B2 matrix to detector input alignment
│   ├── test_metrics.py                 # ROC ties, thresholds and Table 2–3 replay
│   ├── test_pipeline.py                # Seed order, aggregation and feature recovery
│   ├── test_prepare_release.py         # Test selection, safe extraction and conflict handling
│   ├── test_prepare.py                 # Waveform preparation, resuming and hashes
│   ├── test_protocol.py                # Split checks, routing and weight round trips
│   ├── test_readout.py                 # Linear-head statistics, CSAM and class weights
│   ├── test_recipe.py                  # Parse all manual steps without running them
│   ├── test_residual.py                # Audio conversion, separation and B2 parity
│   ├── test_screen_replay.py           # Table 1 score arrays and macro-F1 checks
│   ├── test_screening.py               # Class mapping, feature hashes and fixed probes
│   ├── test_small_splits.py            # Small-split sampling and data validation
│   └── test_small_training.py          # Small-model identities, thresholds and state
├── tools/
│   ├── evaluate_checkpoints.py         # Check inputs or evaluate saved detectors offline
│   ├── export_models.py                # Convert main weights and align B2 with the split
│   ├── pack_ablation.py                # Convert MN-S weights and seed-specific lists
│   ├── pack_baselines.py               # Export the 12 external comparison heads
│   ├── pack_runtime.py                 # Convert author indexes and export exclusions
│   ├── pack_scores.py                  # Align and de-identify Table 2–3 scores
│   ├── pack_screening_scores.py        # Pack Table 1 scores and confusion counts
│   ├── pack_screening.py               # Pack linear heads, statistics and test indices
│   ├── prepare_release.py              # Verify Hub files and extract all or selected inputs
│   └── verify_assets.py                # Verify all or selected external files
└── licenses/
    ├── aasist.txt                      # NAVER AASIST license
    ├── apache.txt                      # Apache 2.0 text for applicable components
    ├── fad.txt                         # FAD license and copyright notice
    └── ssl.txt                         # SSL anti-spoofing license
```

## Tests, citation and license

Install test dependencies and run the suite without fitting. Tests that update parameters, fit transforms or restore optimizers require explicit opt-in. Leave them disabled for input checks.

```sh
python -m pip install -e ".[model,audio,features,test]"
python -m pytest -m "not fitting"
```

Jiajun Xu, Menglu Li and Xiao-Ping Zhang. *What Survives the Codec Shift: Pooled No-Vocals Residuals for Speech Deepfake Detection*, 2026. [Paper](https://arxiv.org/abs/2609.33375) · [Citation metadata](CITATION.cff)

The authors’ contributions use [MIT + NO CLAUDE 1.0](LICENSE), a source-available license with a party-specific restriction. Third-party code, datasets and models retain their own terms. See [NOTICE.md](NOTICE.md).
