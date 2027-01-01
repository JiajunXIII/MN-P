# Table 1 · Build the twelve feature matrices from WAVs

Use this path to regenerate representations before fitting the linear
detectors and source probes. To check existing scores or evaluate the
archived linear heads instead, see [Screening](screening.md).

**The complete B6 stage fits a StandardScaler and an IncrementalPCA.**
If you want frozen feature extraction only, add `--b6-raw-only` or select
spaces that exclude B6. This command never trains an XLS-R encoder, a
detector or a source probe.

## Files and dependencies

- Prepare [the fixed WAV tree and ordered runtime index](preparation.md).
  The root `data/fixed_4s_16k/` contains `asvspoof2019_la/` and
  `codecfake/`. Each input is a mono PCM16 WAV at 16 kHz with 64,000
  samples. An existing tree and its matching `data/splits/runtime.csv`
  let you skip the original recording conversion.
- The full workflow needs **519,876** recordings, including the 735
  low-energy or weak-signal rows. The 140,432-row Table 2 bundle and
  the smaller Table 3 residual cache cannot supply this input.
- Follow [the PyTorch installation notes](assets.md#environment), then run
  `python -m pip install -e ".[model,audio,features]"`. The frontends
  use torchaudio, SciPy, PyWORLD, Demucs, Julius, EnCodec, Transformers and
  scikit-learn. The encoders read local weights with fixed SHA-256 checks.
- For B2 and B4 separated views, obtain the [HTDemucs model](residual.md#local-setup)
  or supply complete, aligned stem caches.
- For B5, place the [EnCodec 24 kHz checkpoint](https://dl.fbaipublicfiles.com/encodec/v0/encodec_24khz-d7cc33bc.th)
  in `models/encodec/`. Its SHA-256 is
  `d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf`.
- For B6, obtain [the pinned XLS-R-300M files](assets.md#frozen-backbone).

## Verify inputs without extraction

This command checks the dependency metadata, model file hashes, runtime
digest, ordered B6 indices and expected WAV filenames. It reads no audio
samples, creates no outputs and does not construct or fit a model. Use
the WAV audit in [preparation](preparation.md) to check audio content.

```sh
python -m mnp.features --check-only --runtime data/splits/runtime.csv --audio data/fixed_4s_16k --output data/features --demucs models/demucs --encodec models/encodec/encodec_24khz-d7cc33bc.th --xlsr models/xlsr --device cpu
```

## Generate features

A full run needs about 3.86 GB for the twelve output matrices and another
25.71 GB for the raw B6 matrix, plus space for the PCA checkpoint, working
memory and temporary files. Saving all 519,141 no-vocals estimates adds
about 66.47 GB of WAV files. Use a fresh output directory outside version
control. Run from the source root after setting `PYTHONHASHSEED=3407`.

```sh
python -m mnp.features --runtime data/splits/runtime.csv --audio data/fixed_4s_16k --output data/features --demucs models/demucs --encodec models/encodec/encodec_24khz-d7cc33bc.th --xlsr models/xlsr --device cuda --batch-size 4 --b6-precision fp16
```

Use `--device cpu --b6-precision fp32` for CPU execution. The default
`--b6-precision auto` uses fp16 on CUDA and fp32 on CPU. Specify
`--workers N` for parallel B3 and WORLD analysis across examples in a batch.
The default of zero performs CPU work in the main process.

For only the pooled residual used by MN-P, a smaller command needs no
EnCodec or XLS-R model. This example writes an independent output tree.
To reuse this matrix for the main or small experiments, point their input
builders at `data/residual_features/b2_demucs_no_vocals_fp_normal.npy`.

```sh
python -m mnp.features --runtime data/splits/runtime.csv --audio data/fixed_4s_16k --output data/residual_features --spaces B2-NV --demucs models/demucs --batch-size 4
```

The combined B1–B4 stage shares the same separated pair across views.
Use either `--demucs models/demucs` for on-demand separation or
`--vocals data/vocals --no-vocals data/no_vocals` for cached stems. Each
cache must mirror the relative paths of the corresponding WAVs.
For a single separated view, only that stem is required. Cross-view
features require both. With on-demand separation, the optional
`--save-no-vocals data/no_vocals` keeps the residual WAVs for later use.
Choose a new directory. Any existing file must match the new samples.
A missing cached stem is an error.

### Keep just the Table 3 residuals

Add `--save-no-vocals data/no_vocals --small-stems-only` to the full
command to save approximately 1.85 GB of no-vocals WAVs. [The cache
writer](../src/mnp/features/stems.py) takes the union of the verified
[Table 3 rosters](../src/mnp/small/splits.py) for seeds 3407, 3411 and
3417. It saves one WAV for each of the **14,434 distinct IDs**. All
519,141 retained examples still contribute to each Table 1 matrix.
This option requires on-demand HTDemucs separation and a representation
that uses the no-vocals signal. It requires the full runtime.

```sh
python -m mnp.features --runtime data/splits/runtime.csv --audio data/fixed_4s_16k --output data/features --demucs models/demucs --encodec models/encodec/encodec_24khz-d7cc33bc.th --xlsr models/xlsr --device cuda --batch-size 4 --b6-precision fp16 --save-no-vocals data/no_vocals --small-stems-only
```

Add `--check-only` to verify the roster union before writing any files.
The resulting cache can supply MN-S through `--no-vocals data/no_vocals`
in [Table 3](ablation.md). It is too small to serve as a complete
Table 1 input cache.

## Which code produces each representation?

| `--spaces` | Columns | Operation |
| --- | ---: | --- |
| B1 | 120 | [LFCC](../src/mnp/features/acoustics.py) with first and second differences, mean and population standard deviation |
| B2-CB | 324 | [Original waveform](../src/mnp/features/crossband.py), with a 127-D core plus 197 energy-region contrasts |
| B2-V, B2-NV | 127 each | [Five pooled blocks](residual.md) on vocals or no-vocals, without region contrasts |
| B2-XV | 27 | [Cross-view relations](../src/mnp/features/crossband.py) across the waveform, stems and reconstruction error |
| B3 | 200 | [Phase derivatives, group delay and circular residuals](../src/mnp/features/acoustics.py) |
| B4, B4-V, B4-NV | 189 each | [WORLD](../src/mnp/features/world.py) pitch, envelope, aperiodicity and coupling using DIO and StoneMask |
| B4-XV | 38 | [WORLD relations](../src/mnp/features/world.py) and waveform reconstruction statistics |
| B5 | 72 | [Frozen EnCodec](../src/mnp/features/codec.py) at 6 kb/s, with eight codebooks and seven reconstruction-error descriptors |
| B6 | 256 | [Layer-bank differences](../src/mnp/features/hierarchy.py), standardized and projected from 12,363 dimensions |

The [candidate table](screening.md#results-and-correction) lists every
matrix filename and identifies the B2-CB / B2-XV label discrepancy.
The 127-D core must always be finite. The entire 197-D B2-CB region
block can be missing if too few frames satisfy the energy masks. The
Table 1 training routine imputes missing values from the training split.

## B6 row order and precision

1. The historical extractor used all 519,876 pre-filter rows. Index them
   by `source_row`. The portable implementation normalizes each waveform,
   runs frozen XLS-R, and expects 199 time steps per layer. It averages
   hidden states 4–7, 8–11 and 21–24 separately. Each bank contributes
   temporal moments. Each pair supplies moment differences and sequence
   comparisons. Aggregation after the bank averages uses float32.
2. The original quality audit recorded fp16 for B6. This differs from
   the Table 2 token encoder. The raw file is
   `_state/b6_xlsr_hierarchical_raw.npy` under the feature output.
3. Use only the **273,410 pre-filter train rows**, in their original
   order, to fit the scaler and 256-component IncrementalPCA. The code
   uses the research script's 4,096-row default. A final batch
   shorter than 256 is merged into its predecessor for the PCA fit.
   The archived summary confirms the row counts and dimensions. It does
   not establish the original encoder or PCA batch sizes.
4. Transform the full matrix in pre-filter order and retain only rows
   with a nonnegative normal ID. The 519,141 output rows include **273,027**
   retained training examples. B1–B5 are per-utterance descriptors and
   can skip excluded inputs because they do not fit a corpus transform.

The local projection checkpoint is the numeric `_state/projection.npz`.
The code does not unpickle external estimator objects. To stop after
B6 raw extraction, add `--b6-raw-only`. When ready to fit PCA, repeat
the same command with `--resume` and omit `--b6-raw-only`.

## Checks and recovery

Each finished matrix is a float32 `.npy` in retained runtime order.
Keep the matching `.json` sidecar with it. It records
`schema=mnp-features-v1`, the representation name, dimensions, status,
runtime and array SHA-256 values, device, batch size and library versions.
The B6 file also records the precision, training count, PCA dimensions,
raw digest and fitted projection SHA-256.
[The readout code](../src/mnp/fit_screening.py) checks the matrix
metadata before fitting. A regenerated matrix may differ numerically from
the authors' archive, particularly after separation or PCA.

- Add `--resume` to the original command after an interruption. Keep the
  same paths, files, group of spaces, batch size and software environment.
  Completed prefixes are checked before new rows are written. Local progress
  records bind input roots and settings. Keep the files in those roots
  unchanged. Progress is saved at batch boundaries about every 128 rows.
- Once B6 projection starts, keep the exact `_state/projection.npz`.
  Resume checks its SHA-256 before reading the saved scaler and PCA
  arrays. A missing or altered transform stops the run, even if the
  projected matrix is complete. Restore the exact file or use a new
  output directory.
- Keep the same stem output root and selection flags on resume.
  Progress records contain a cumulative SHA-256 over the saved IDs,
  relative paths and WAV file digests in runtime order. The writer reads
  these files again before publishing sidecars and on every resume,
  including completed groups. Missing or changed files stop recovery.
  Files beyond the last committed prefix must match the regenerated
  samples before they can be reused.
- A preallocated matrix can have its final size before extraction ends.
  A missing sidecar means the result is incomplete. Keep the `_state/`
  directory for interruption recovery. Do not use a partial matrix to
  fit a readout.
- The optional `--smoke` mode limits extraction to four retained examples
  in a separate `smoke/` directory. It skips PCA and cannot produce paper
  results. A file from that directory cannot replace a full matrix.
