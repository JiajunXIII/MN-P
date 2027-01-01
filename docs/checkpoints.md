# Evaluate the original MN-P checkpoints

[English README](../README.md#evaluate-checkpoints) · [中文 README](../README.zh-CN.md#使用作者权重复评) · [Paper-to-code checklist](paper-map.md) · [Numerical comparisons](../protocol/checkpoint_results.csv)

Use this route to obtain predictions from the authors’ detectors. The helper works offline and only evaluates existing weights. It takes a new output directory and reads local inputs. Use the [two Hub downloads](../README.md#evaluate-checkpoints) once available, or use matching local copies. Read the [research-use and copyright notice](../README.md#research-use-copyright-and-contact).

## File checklist

All paths below are relative to the **assembled** input root. Use [the preparation tool](../tools/prepare_release.py) to verify the downloads, remove the grouping prefixes and unpack the audio. Keep original names and exact CSV line endings. Use materialized files under the selected root, not links to an external snapshot cache.

| Hub group | Local path | Files | Size | Use |
| --- | --- | ---: | ---: | --- |
| `01-model` | `assets/weights/*.safetensors` | 12 | 544.84 MB | Table 2 main systems, 4 × 3 seeds |
| `01-model` | `assets/baselines/*.safetensors` | 12 | 598.56 MB | Table 2 comparisons, 4 × 3 seeds |
| `01-model` | `assets/ablation/mn-s-*.safetensors` | 3 | 138.84 MB | Table 3 MN-S |
| `02-scores` | `assets/scores/screening.npz`, `scores.npz` | 2 | 11.73 MB | Historical score replay only |
| `03-evaluation` | `assets/screening/screening.safetensors` | 1 | 1.47 MB | Table 1 heads, training statistics and ordered test metadata |
| `03-evaluation` | `data/features/*.npy` | 12 | 3.86 GB | All twelve full, ordered matrices |
| `03-evaluation` | `assets/inputs/manifest.csv`, `b2.npy`, `inputs.json` | 3 | 79.73 MB | Table 2 manifests and pooled features |
| `03-evaluation` | `assets/ablation/test-*.csv` | 3 | 0.38 MB | Seed-specific MN-S test lists |
| `04-training` | `assets/splits/` and `assets/small/` | 11 | 57.71 MB | Rebuilding the corpus or training small-split systems |
| Upstream | `models/xlsr/{config.json,pytorch_model.bin}` | 2 | 1.27 GB | Frozen XLS-R for Tables 2 and 3 |
| `05-audio` | `data/fixed_4s_16k/` | 43,538 | 5.57 GB | Union of the Table 2 and MN-S test waveforms |
| `05-audio` | `data/no_vocals/` | 5,888 | 753.92 MB | Matching MN-S test residuals |

Sizes use decimal units. The evaluation step can ignore scores and training data once all inputs are assembled. For the main result alone, select `mn-p-aasist-3407.safetensors`, `mn-p-aasist-3411.safetensors` and `mn-p-aasist-3417.safetensors` (139.10 MB), the 79.73 MB Table 2 inputs, the [pinned encoder](assets.md#frozen-backbone) and 39,996 test WAVs. The B2 descriptor uses all 140,432 rows to verify the training statistics. Do not truncate the CSV or array.

The screening head bundle is grouped with the evaluation data because it contains row IDs and labels. Table 1 uses 519,141 rows in each matrix. The smaller detector cache is unsuitable for screening. The original matrices have [individual SHA-256 hashes](../protocol/matrices.sha256) and [precise candidate names](screening.md#results-and-correction). Re-extraction can change those bytes. Use the archived matrix set with the matching fixed heads.

## Selective downloads

For all three tables use the [full route](../README.md#evaluate-checkpoints). For just the Table 2 MN-P-AASIST row, use these commands from the source root after installing the model dependencies. The two Hub downloads below contain three MN-P-AASIST heads, three input files, four audio ZIPs and the WAV checksum list. They omit the 12 screening matrices. The pinned encoder is a separate upstream download.

```sh
hf download JiajunX/MN-P --include "01-model/assets/weights/mn-p-aasist-*.safetensors" --local-dir downloads/model
hf download JiajunX/MN-P-Reproduction --repo-type dataset --include "03-evaluation/assets/inputs/*" "05-audio/*-shared.zip" "05-audio/*-table2-only.zip" "05-audio/WAV_SHA256SUMS.txt" --local-dir downloads/dataset
hf download facebook/wav2vec2-xls-r-300m config.json pytorch_model.bin --revision 1a640f32ac3e39899438a2931f9924c02f080a54 --local-dir models/xlsr
python tools/prepare_release.py --model-dir downloads/model --dataset-dir downloads/dataset --task mn-p-aasist --root .
python tools/evaluate_checkpoints.py --task mn-p-aasist --check-only
python tools/evaluate_checkpoints.py --task mn-p-aasist --device cuda --output runs/mn-p-aasist
```

For score replay alone, use an environment with NumPy and the Hub CLI.

```sh
python -m pip install -e . "huggingface_hub[cli]>=0.34,<1"
hf download JiajunX/MN-P-Reproduction --repo-type dataset --include "02-scores/assets/scores/*.npz" --local-dir downloads/dataset
python tools/prepare_release.py --dataset-dir downloads/dataset --task scores --root .
python -m mnp.screen_replay assets/scores/screening.npz
python -m mnp.replay assets/scores/scores.npz --by-seed
```

The preparation tool also accepts `table1`, `table2`, `table3-mns` and `training`. For `table1`, `scores` or `training` only `--dataset-dir` is needed. The preparation task `all` assembles every group including optional training inputs and score files. The evaluator's `all` task only reads inputs used by the available checkpoints.

## Assembled layout

The model repository is rooted at [JiajunX/MN-P](https://huggingface.co/JiajunX/MN-P). The Dataset repository is rooted at [JiajunX/MN-P-Reproduction](https://huggingface.co/datasets/JiajunX/MN-P-Reproduction). Preserve the group names in your downloads. The preparation command removes the five group prefixes when building this layout. The encoder is obtained directly from the upstream provider.

```text
input-root/
├── assets/
│   ├── weights/        # Table 2 main heads
│   ├── baselines/      # Table 2 comparison heads
│   ├── ablation/       # MN-S heads and matching test CSVs
│   ├── screening/      # Table 1 linear heads and ordered targets
│   ├── inputs/         # Table 2 manifest, B2 and descriptors
│   ├── scores/         # Optional archived replay
│   ├── small/          # Optional small-split training inputs
│   └── splits/         # Optional runtime and energy exclusions
├── data/
│   ├── features/       # 12 archived matrices
│   ├── fixed_4s_16k/   # 43,538 test recordings
│   └── no_vocals/      # 5,888 MN-S test residuals
└── models/xlsr/        # config.json and pytorch_model.bin
```

```sh
python tools/prepare_release.py --model-dir downloads/model --dataset-dir downloads/dataset --check-only
python tools/prepare_release.py --model-dir downloads/model --dataset-dir downloads/dataset --root .
```

The first command verifies the two downloads and the audio inside the archives without writing anything. The second performs the same input checks, copies files, verifies extracted bytes and reuses identical files. Conflicts stop preparation. If interrupted, use a fresh root when a partial file is reported. You can pass an external `--root` to both helpers and point the evaluator to a separate `--xlsr` directory. To avoid mixing training and evaluation files, keep full-corpus rebuilds in a different directory.

### Audio selection

The [Dataset card](https://huggingface.co/datasets/JiajunX/MN-P-Reproduction#test-audio) lists all eight ZIPs. In both ASVspoof and Codecfake, use these filename suffixes under `05-audio/`.

| Task | Required ZIP suffixes per corpus | Result |
| --- | --- | --- |
| `mn-p-aasist` or `table2` | `-shared.zip`, `-table2-only.zip` | 39,996 original WAVs |
| `table3-mns` | `-shared.zip`, `-table3-only.zip`, `-table3-no-vocals.zip` | 5,888 distinct pairs |
| `all` | All four suffixes | 43,538 originals and 5,888 residuals |

Always include `05-audio/WAV_SHA256SUMS.txt` with an audio selection. The SHA-256 values of the entire ZIPs and the member list are pinned in [hf-dataset.sha256](../protocol/hf-dataset.sha256). A file browser or manual extractor must preserve each complete relative path. The original 519,876-recording training and screening corpus is not included in these eight ZIPs.

## Prepare test audio

**Optional.** Skip raw conversion when using the processed test WAVs in `05-audio`. You can still verify the Table 2 PCM fingerprint with the second command below.

Obtain the corpora and labels from their providers under their respective terms. See [the expected original layout](preparation.md#prepare-from-original-corpora) and [attribution](../NOTICE.md). With authorized fixed WAVs, keep the `asvspoof2019_la/` and `codecfake/` subtrees intact. Each clip is mono PCM16, 16 kHz and 64,000 samples. Install the `audio` extra for resampling from the original recordings.

For Table 2, the first command prepares only the primary test clips. Skip it if those WAVs exist. The second command reads them back and compares the PCM stream with the paper fingerprint.

```sh
python -m mnp.prepare --manifest assets/inputs/manifest.csv --split test --audio data/fixed_4s_16k --asvspoof-la raw/LA --codecfake raw/Codecfake
python -m mnp.prepare --manifest assets/inputs/manifest.csv --split test --audio data/fixed_4s_16k --check --verify-paper --workers 4
```

For Table 3, prepare all three historical test lists. Shared recordings are reused. There are 6,000 seed-specific rows and 5,888 distinct paths, of which 2,346 also occur in Table 2. The combined original-audio requirement is 43,538 distinct clips. The `--verify-paper` PCM option applies to the Table 2 manifest only.

```sh
python -m mnp.prepare --manifest assets/ablation/test-3407.csv --split test --audio data/fixed_4s_16k --asvspoof-la raw/LA --codecfake raw/Codecfake
python -m mnp.prepare --manifest assets/ablation/test-3411.csv --split test --audio data/fixed_4s_16k --asvspoof-la raw/LA --codecfake raw/Codecfake
python -m mnp.prepare --manifest assets/ablation/test-3417.csv --split test --audio data/fixed_4s_16k --asvspoof-la raw/LA --codecfake raw/Codecfake
```

For fixed-input MN-S evaluation, mirror the corresponding 5,888 no-vocals WAVs under `data/no_vocals/`. If only original recordings are available, [MN-S can use local HTDemucs](ablation.md#run-mn-s) through the individual evaluator. The output can differ from the cached-stem evaluation. The 14,434-pair requirement in the training guide covers all three splits and is unnecessary for the archived test-only route.

## Check before inference

Run these commands from a source checkout or unpacked source archive. The helper is in `tools/`. It uses the Python standard library for preflight and the selected interpreter's installed dependencies for inference.

```sh
python tools/evaluate_checkpoints.py --task all --check-only
python tools/evaluate_checkpoints.py --task all --device cuda --output runs/checkpoints
```

The preflight checks SHA-256 for 46 payload files and 2 XLS-R files plus the presence of each required waveform. It does not decode audio, verify individual PCM hashes, download files, extract features or run a model. The helper defaults to CPU. Select `cuda` explicitly for GPU inference. A partial input set can be used with a narrower task. Existing output directories are refused.

- `table1` writes `table1/table1.csv` with all 12 candidates and a companion `run.json`.
- `mn-p-aasist` writes a three-seed report in `main/metrics.json`.
- `table2` evaluates the main and baseline families separately and combines the reports in `tables/`.
- `table3-mns` writes the three original MN-S results to `mn-s.json`.
- `all` evaluates every available checkpoint. It writes Tables 1–2 to `tables/tables.md`, keeps the individual CSVs and stores the MN-S report separately. The two historical Table 3 rows without weights remain [score-only](../README.md#replay-archived-scores). No fresh three-row Table 3 is fabricated.

Training and replay are separate tasks. Checkpoint reports contain real evaluation outputs. Keep per-utterance predictions local.

## Individual evaluators

These module commands also work with an installed wheel and matching extras. They assume that your current directory contains `assets/`, `models/` and `data/`.

```sh
python -m mnp --row 50220 --inputs assets/inputs --audio-root data/fixed_4s_16k --weights assets/weights/mn-p-aasist-3407.safetensors --xlsr models/xlsr
python -m mnp.screening --bundle assets/screening/screening.safetensors --features data/features --device cuda --output runs/table1-fixed
python -m mnp.evaluate --inputs assets/inputs --audio data/fixed_4s_16k --xlsr models/xlsr --weights assets/weights/mn-p-aasist-3407.safetensors assets/weights/mn-p-aasist-3411.safetensors assets/weights/mn-p-aasist-3417.safetensors --device cuda --output runs/main-fixed
python -m mnp.baselines evaluate --manifest assets/inputs/manifest.csv --audio data/fixed_4s_16k --xlsr models/xlsr --weights assets/baselines/fad-3407.safetensors assets/baselines/fad-3411.safetensors assets/baselines/fad-3417.safetensors --device cuda --output runs/fad-fixed
python -m mnp.ablation --bundle assets/ablation --audio data/fixed_4s_16k --no-vocals data/no_vocals --xlsr models/xlsr --device cuda --output runs/mn-s-fixed.json
```

For a new recording use the audio extra and [the HTDemucs files](residual.md#local-setup). A model decision alone cannot establish authenticity.

```sh
python -m mnp --weights assets/weights/mn-p-aasist-3407.safetensors --xlsr models/xlsr --demucs models/demucs --audio example.wav
```

## Comparing results

[checkpoint_results.csv](../protocol/checkpoint_results.csv) contains aggregate values only. A blank `printed` field marks a candidate outside Table 1's six published rows. A blank `reevaluated` field marks a historical checkpoint that was never saved. Source F1 is a fraction, while the remaining metrics are percentages. See [checkpoint comparisons](experiments.md#independent-checkpoint-check) for device settings and differences. The score archive remains the reference for the original arithmetic.
