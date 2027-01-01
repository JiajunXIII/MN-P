# Prepare the corpus and rebuild the paper index

Choose the route that matches your local files. Run commands from the source root. Install the
`model` extra for the roster commands and add `audio` for raw resampling or separation.
For fixed checkpoints, the [Dataset](https://huggingface.co/datasets/JiajunX/MN-P-Reproduction) includes the processed test audio and MN-S residuals under `05-audio`. [Verify and extract](checkpoints.md#assembled-layout) those files first. The raw route below is optional for users with test inputs. See the [corpus terms](../NOTICE.md).

| Inputs on hand | Route | Output |
| --- | --- | --- |
| All 519,876 fixed WAVs and 14 official label files | [Read-only waveform check](#build-from-existing-fixed-wavs) | Verified `runtime.csv` |
| Official labels and the audited list of 735 excluded positions | [Metadata only](#build-from-labels-and-exclusions) | Same `runtime.csv`, without reading any WAVs |
| An authorized copy of the original corpora | [Full preparation](#prepare-from-original-corpora) | Fixed WAV tree and `runtime.csv` |
| A supplied `assets/splits/runtime.csv` | Use it directly where a command expects `--runtime` | No roster rebuild required |
| Only the main or small test set and its manifest | [Selected recordings](#check-an-existing-wav-tree) | Validate or prepare just the requested WAVs |

## Build from existing fixed WAVs

Set `--audio` to the parent of `asvspoof2019_la/` and `codecfake/`. The two label roots need
only the protocol files shown [below](#prepare-from-original-corpora). The fixed WAVs have
already been resampled, converted to mono, cropped or repeated to four seconds, and saved as
PCM16. With `--fixed-only`, the command opens the WAVs read-only and fails on any missing
or malformed clip. It never tries to find the original recording or write a replacement.
Choose a new CSV path outside the waveform tree.

```sh
python -m mnp.build_runtime --asvspoof-la raw/LA --codecfake raw/Codecfake --audio data/fixed_4s_16k --fixed-only --workers 4 --output data/splits/runtime.csv
```

The command recomputes the energy decision for each clip and checks the resulting CSV against
the paper digest. This checks row order and energy membership. Use the [PCM audit](#check-an-existing-wav-tree)
for sample-level equality on the main split.

## Build from labels and exclusions

Use this faster path when the 735 energy decisions are already trusted. The command reads
the original label files and `assets/splits/exclusions.txt`, a sorted list of zero-based
`source_row` positions, one integer per line. It does not inspect or produce audio. Select
one build command per output path.

```sh
python -m mnp.build_runtime --asvspoof-la raw/LA --codecfake raw/Codecfake --exclusions assets/splits/exclusions.txt --output data/splits/runtime.csv
```

The [14 label file digests](../protocol/labels.sha256) describe the exact text files used in the verification. The official protocols and exclusions reproduced the archived CSV byte-for-byte. The SHA-256
digest of the UTF-8 file with LF endings is
`e3a9b84be1284862b6b4bbfbe6436fd2adab1ebbcaaec072b6760a63fcbc9fb0`.
The writer checks the digest before creating the output. A mismatch indicates differences
in label files, order or energy membership. Keep the original protocols in file order.

## How the three tables share the index

ASVspoof 2019 LA contributes train, dev and eval in that order. The archived empty training clip
`LA_T_8509212` is excluded. Codecfake contributes train, dev, C1–C7, A1 and A2 in order.
The paper's English speech protocol retains VCTK-like speaker identifiers (`p` followed by
digits), excludes L3/A3, and preserves filenames separately within each subset. Genuine A1
and A2 examples retain their L1 or L2 source field and binary label 0. F07 fakes and their
bona fide C7 controls form the codec-unseen bucket.

| Split | Before energy filtering | Retained | Excluded |
| --- | ---: | ---: | ---: |
| Train | 273,410 | 273,027 | 383 |
| Dev | 55,350 | 55,269 | 81 |
| Test | 191,116 | 190,845 | 271 |
| **Total** | **519,876** | **519,141** | **735** |

- `source_row` indexes all 519,876 eligible clips. The B6 scaler and IncrementalPCA use
  the 273,410 pre-filter training rows. Keep the 735 lower-energy clips for this operation.
- `id` is the compact index into each of the 12 [Table 1 matrices](screening.md). Retained
  clips have RMS ≥ 0.01 and peak ≥ 0.03. Excluded clips have `id=-1`. Never use -1 to index
  a NumPy matrix.
- The other fields are the corpus-relative WAV `path`, `split`, binary `label`, `bucket`,
  `dataset`, `domain`, `source` and `speaker`. Paths are resolved under the WAV root supplied
  on the command line. The CSV contains no host-specific drive names.
- Use the same runtime file with `mnp.splits` for Table 2 and `mnp.small build` for Table 3.
  Inside the resulting manifests, row **positions** align with their own compact B2 arrays.
  The `id` field remains the full Table 1 matrix index. Do not sort these files.

## Check an existing WAV tree

The main experiment uses 50,758 train, 49,678 development and 39,996 test utterances.
To evaluate an existing detector you need only the test WAVs, the corresponding input
bundle and the relevant weights. The following command checks the requested manifest
entries without accessing either original corpus or writing output files.

```bash
python -m mnp.prepare --manifest assets/inputs/manifest.csv --audio data/fixed_4s_16k --check --split test
```

Omit `--split` for all three splits. Only the paths listed in the manifest are checked. Extra files in the same directory are ignored. The audit decodes each file as mono PCM16 WAV at 16 kHz with exactly 64,000 samples, verifies RMS ≥ 0.01 and peak absolute amplitude ≥ 0.03, and reports the number of invalid entries. Missing, corrupt or low-energy files yield a nonzero exit status and no digest for their split.

To catch silent row swaps or changed waveforms that still pass those checks, add `--verify-paper`. It compares the exact manifest checksum and the SHA-256 digest of each selected split against the archive. The digest covers all signed little-endian PCM16 samples concatenated in manifest order, excluding file headers. Four worker threads can process independent recordings in parallel without changing the digest.

```bash
python -m mnp.prepare --manifest assets/inputs/manifest.csv --audio data/fixed_4s_16k --check --verify-paper --workers 4
```

The JSON output includes `matches_paper_pcm` for each selected split. An exact match verifies the sample values. Resampling with other library versions can change some values. A failed digest check means the local PCM differs from the archived inputs even if every file is decodable.

All 140,432 files in the authors' main experiment archive passed the format and energy audit. The minimum RMS and minimum peak in each row may come from different recordings.

| Split | Valid WAVs | Minimum RMS | Minimum peak |
| --- | ---: | ---: | ---: |
| Train | 50,758 | 0.010100 | 0.044769 |
| Development | 49,678 | 0.011286 | 0.049103 |
| Test | 39,996 | 0.011343 | 0.031250 |

## Prepare from original corpora

1. Download `LA.zip` from the [ASVspoof 2019 database](https://datashare.ed.ac.uk/handle/10283/3336). Extract the `LA` directory under `raw/`. Keep the three CM protocols and the train, dev and eval FLAC directories.
2. Follow the [Codecfake release index](https://github.com/xieyuankun/Codecfake). Download [labels and training part 1](https://zenodo.org/records/13838106), [part 2](https://zenodo.org/records/13841652), [part 3](https://zenodo.org/records/13853860), [development](https://zenodo.org/records/13841216), [C1–C6 and A1–A2](https://zenodo.org/records/13838823) and [C7](https://zenodo.org/records/11125029). The English protocol excludes A3.
3. Keep all volumes for each split together. Use a split-ZIP extractor such as 7-Zip. Open `train_split.zip` with `.z01` through `.z16` present, and `dev_split.zip` with `.z01` and `.z02` present. Extract the label archive and the individual test ZIPs. Arrange the files directly under `raw/Codecfake/label/`, `train/`, `dev/` and `test/{C1…C7,A1,A2}/`. Keep original filenames and the order of each protocol. Avoid an extra directory level.

You can use any two corpus roots with the layout below. The full protocol needs three CM protocols and eleven Codecfake label files. Check their unmodified bytes with `python tools/verify_assets.py raw --manifest protocol/labels.sha256`. Only the raw preparation route also needs all the original recordings.

```text
raw/
  LA/
    ASVspoof2019_LA_cm_protocols/   # official CM .txt files
    ASVspoof2019_LA_train/flac/
    ASVspoof2019_LA_dev/flac/
    ASVspoof2019_LA_eval/flac/
  Codecfake/
    label/                         # train.txt, dev.txt, C1.txt ... C7.txt, A1.txt, A2.txt
    train/
    dev/
    test/
      C1/ ... C7/
      A1/ A2/
```

For the full paper corpus, this route prepares all 519,876 eligible files and computes
the energy mask. It accepts correctly formatted existing clips, creates missing ones,
and keeps the lower-energy recordings needed to fit B6. Give it a fresh directory if
you want to regenerate every recording. Budget roughly 66.57 GB for the fixed audio
alone. The full conversion from raw recordings was not rerun on the validation host.

```sh
python -m mnp.build_runtime --asvspoof-la raw/LA --codecfake raw/Codecfake --audio data/fixed_4s_16k --workers 4 --output data/splits/runtime.csv
```

If you only need selected recordings for Table 2, use a supplied or regenerated manifest.
For a test-only rebuild you can omit the training and development directories and protocols.

```bash
python -m mnp.prepare --manifest assets/inputs/manifest.csv --audio data/fixed_4s_16k --asvspoof-la raw/LA --codecfake raw/Codecfake --split test
```

The command checks the binary labels against the official protocols before writing audio. ASVspoof `eval` maps to the test split. Codecfake source filenames come directly from each label file and retain their original extensions. Real is 0 and fake is 1. The protocol uses the two English ALM subsets A1 and A2.

For each missing WAV, the tool averages the channels, resamples to 16 kHz if needed, takes the first four seconds or repeats short waveforms to four seconds, then converts to PCM16. The output follows the relative path in the manifest. There is no per-utterance amplitude normalization. The command rechecks existing outputs and never overwrites them. To resume, repeat the same command. If a pre-existing file fails validation, inspect it by its reported manifest ID and provide a corrected file or select a fresh output tree.

Offline separation and 127-dimensional B2 extraction are [separate steps](residual.md). Use
the archived B2 values when comparing checkpoints against the reported results. Table 3
has its own [small-split manifests](ablation.md).

## Rebuild the portable roster from author archives

Maintainers with the historical split, energy audit and normal runtime can export both
portable files from the source directory. Set the three input variables to the corresponding
CSV paths. The tool checks all three original digests and every retained row's source ID.

```sh
python tools/pack_runtime.py --split "$PHASE2_SPLIT" --energy "$ENERGY_AUDIT" --normal "$NORMAL_INDEX" --output assets/splits/runtime.csv --exclusions-output assets/splits/exclusions.txt
```

The export requires new output paths. The corpus-relative names and speaker codes in this
index are linkable to the underlying data. Review permissions before sharing the roster.
