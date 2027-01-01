# Assets and installation

The [GitHub source](https://github.com/JiajunXIII/MN-P) contains the code and reference checksums. The [Model](https://huggingface.co/JiajunX/MN-P) hosts detector heads in `01-model`. The [Dataset](https://huggingface.co/datasets/JiajunX/MN-P-Reproduction) contains `02-scores`, `03-evaluation`, `04-training` and `05-audio`. The last group includes eight ZIP files with the fixed test WAVs and MN-S residuals. Run the [checkpoint quick start](../README.md#evaluate-checkpoints) once the repositories are accessible to you.

For evaluation with the original checkpoints, start with [the per-task file checklist](checkpoints.md#file-checklist). It lists the test-only inputs and the five offline tasks. The [independent checkpoint comparison](experiments.md#independent-checkpoint-check) records what was measured with the saved weights.

## Environment

Use Python 3.10–3.12 and run source installation commands from the directory containing
[`pyproject.toml`](../pyproject.toml). Create an isolated environment with uv.

```sh
uv venv --seed --python 3.10
```

Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash.
Choose one installation path. [`requirements.txt`](../requirements.txt) selects the `model`,
`audio` and `features` extras defined in `pyproject.toml`. Both pip and uv accept it. Only the test suite needs
the `test` extra.

| Task | Command from the source root |
| --- | --- |
| Replay all tables with NumPy | `python -m pip install -e .` |
| Work with fixed matrices, WAVs and cached features | `python -m pip install -e ".[model]"` |
| Train, evaluate and process new audio | `python -m pip install -r requirements.txt` |
| Install test dependencies too | `python -m pip install -e ".[model,audio,features,test]"` |

On some platforms PyWORLD builds a native extension. Install the platform's C++ build tools if a wheel is unavailable. Run `python -m pytest -m "not fitting"` for the suite without optimization or fitting. The optional integration checks use `MNP_XLSR`, `MNP_DEMUCS_DIR` and `MNP_ENCODEC` when corresponding local weights are supplied.
For the last three rows, choose PyTorch builds that match your device first.
For example, the following uv commands target CUDA 12.8.

```sh
uv pip install torch==2.7.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install -r requirements.txt
uv pip check
```

For a CPU build, use the [PyTorch selector](https://pytorch.org/get-started/locally/) to install the matching torch and torchaudio builds first. Omit the `audio` extra if using only the prepared WAVs and B2. For pip, replace `uv pip` by `python -m pip` inside a pip-enabled environment.

With a wheel, install the file directly, e.g. `python -m pip install mn_p_detector-0.2.2-py3-none-any.whl`
for score replay or `python -m pip install "mn_p_detector-0.2.2-py3-none-any.whl[model,audio,features]"`
for the full runtime. The editable commands and files under `tools/` require the source package.

The archived main run used Linux, Python 3.9.25, torch 2.8.0 with CUDA 12.8, Transformers 4.57.1 and NumPy 1.23.5.
The portable package requires Python 3.10–3.12. [The Windows environment snapshot](../protocol/windows-py310-cu128.txt)
records dependencies in the isolated Python 3.10.15 release verification environment, including test dependencies. Its CUDA wheels are platform-specific.
The full 0.2.0 checkpoint evaluation used Python 3.10.15, Torch 2.7.0+cu128, Transformers 4.57.1 and NumPy 1.26.4. The 0.2.2 helper dispatches the same evaluator modules. See [the comparison](experiments.md#independent-checkpoint-check).

## Optional downloads

Follow [the checkpoint guide](checkpoints.md#assembled-layout) for the download and extraction layout. The eight archives supply the complete **test-only** audio required by the saved models. The following table also lists larger inputs required to train or extract the full corpus. Full raw recordings must come from the original sources.

| Directory | Contents | When needed |
| --- | --- | --- |
| `assets/scores/` | `screening.npz` (8.28 MB) | Table 1 binary scores and probe confusion matrices |
| `assets/scores/` | `scores.npz` (3.45 MB) | Table 2 and 3 scores, labels and dev thresholds |
| `assets/weights/` | 12 detector files (44–47 MB each) | One system and seed at a time, or several at once |
| `assets/inputs/` | `manifest.csv`, `b2.npy`, `inputs.json` (79.7 MB total) | Paper split for training and checkpoint evaluation |
| `assets/screening/` | `screening.safetensors` (1.47 MB) | Table 1 trained readouts |
| `assets/baselines/` | 12 comparison heads (598.56 MB) | Evaluate [the four baselines](baselines.md) on Table 2 |
| `assets/splits/` | `runtime.csv` and `exclusions.txt` (49.19 MB) | Skip roster generation or recover the roster from labels |
| `assets/small/{seed}/` | Three manifests, three B2 caches and three descriptors in total (8.52 MB) | Table 3 fresh training and evaluation, one directory per seed |
| `data/features/` | 12 external matrices (3.86 GB) | Evaluate or fit [screening heads](screening.md) and select B2-NV rows for Tables 2 and 3 |
| `assets/ablation/` | Three MN-S models and three test lists | Table 3 sequence inference |
| `data/fixed_4s_16k/` | 519,876 PCM16 WAVs (66.57 GB) | Regenerate features, train and evaluate detectors |
| `data/no_vocals/` | 14,434 distinct no-vocals WAVs (1.85 GB) | All Table 3 splits. The archived test route needs 5,888 pairs |

MB and GB are decimal units. The [Model manifest](../protocol/hf-model.sha256) and [Dataset manifest](../protocol/hf-dataset.sha256) use the download paths. The following manifests apply after assembly. For individual tasks use `python tools/evaluate_checkpoints.py --task table1 --check-only` or the `--only` selectors below. The two author manifests have disjoint paths.
[assets.sha256](../protocol/assets.sha256) covers 24 files.
[training-assets.sha256](../protocol/training-assets.sha256) covers 23 more,
including the comparison heads. Keep each directory name when downloading
a subset. [matrices.sha256](../protocol/matrices.sha256) expects flat matrix
files. [labels.sha256](../protocol/labels.sha256) expects the original 14
text files under `raw/LA` and `raw/Codecfake`. A change to text line endings
will change file digests. The generated runtime CSV has its own fixed digest.

```sh
python tools/verify_assets.py assets --only scores
python tools/verify_assets.py assets --only inputs weights/mn-p-aasist-3407.safetensors
python tools/verify_assets.py assets --manifest protocol/training-assets.sha256 --only baselines
python tools/verify_assets.py assets
python tools/verify_assets.py assets --manifest protocol/training-assets.sha256
python tools/verify_assets.py data/features --manifest protocol/matrices.sha256
python tools/verify_assets.py raw --manifest protocol/labels.sha256
```

For archived data using a nested matrix directory, `mnp.audit` resolves the
supported [matrix layouts](screening.md#evaluate-fixed-readouts). With all
three tables available, use this command to verify the roster, the fixed
readouts' test metadata and the exact selected B2 values without starting
a model or fitting a transform.

```sh
python -m mnp.audit --runtime assets/splits/runtime.csv --features data/features --inputs assets/inputs --small assets/small --bundle assets/screening/screening.safetensors
```

For your own extraction, omit `--bundle` and add `--recomputed`. Point the
three roster arguments at your generated files. The audit checks matrix
content and row assignment. Use [WAV validation](preparation.md) for audio.

## Frozen backbone

Obtain [facebook/wav2vec2-xls-r-300m](https://huggingface.co/facebook/wav2vec2-xls-r-300m/tree/1a640f32ac3e39899438a2931f9924c02f080a54) at revision `1a640f32ac3e39899438a2931f9924c02f080a54`. The following command uses the Hugging Face client installed with the model extra. Run it only when you need to download the encoder.

```sh
python -c "from huggingface_hub import snapshot_download; snapshot_download('facebook/wav2vec2-xls-r-300m', revision='1a640f32ac3e39899438a2931f9924c02f080a54', allow_patterns=['config.json','pytorch_model.bin'], local_dir='models/xlsr')"
```

The detector validates these two files and loads them offline. The SHA-256 values are in [weights.py](../src/mnp/weights.py). The released heads contain no frozen encoder weights, private file paths, optimizer slots or random generator states.

For new audio, place the [official HTDemucs checkpoint](https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th) at `models/demucs/955717e8-8726e21a.th`. [Residual extraction](residual.md) gives its digest and preprocessing details.

For B5 use the [official EnCodec 24 kHz checkpoint](https://dl.fbaipublicfiles.com/encodec/v0/encodec_24khz-d7cc33bc.th). See [the feature guide](features.md#files-and-dependencies) for the filename and digest. No model is downloaded on import.

## Maintainers

The scripts under `tools/` convert the original, trusted experiment archives. None is needed for ordinary inference. `ARCHIVE_ROOT` contains the original metadata, processed features and seed 3407. `RUNS_ROOT` contains the later runs and the matched comparison. Both are parents of `experiments/`. Use a fresh output directory for each release.

```sh
python tools/export_models.py --archive-root "$ARCHIVE_ROOT" --runs-root "$RUNS_ROOT" --output assets
python tools/pack_scores.py --archive-root "$ARCHIVE_ROOT" --runs-root "$RUNS_ROOT" --output assets/scores/scores.npz
```

See [preparation](preparation.md#rebuild-the-portable-roster-from-author-archives), [screening](screening.md), [baselines](baselines.md) and [ablation](ablation.md) for the remaining archive exporters. A new export can differ byte-for-byte because the score order is randomized and serialization metadata may change. Verify the values and issue new release hashes for newly exported artifacts. Keep the archived input hashes pinned in source.

The two score files have no utterance identifiers, speaker fields or audio paths. The main and MN-S manifests contain corpus-relative identifiers. The screening bundle retains row references. Treat these as separate disclosure decisions. Review [the distribution terms](../NOTICE.md) before making any group public.
