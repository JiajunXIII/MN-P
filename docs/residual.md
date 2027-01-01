# Extracting pooled no-vocals features

Use the released `b2.npy` in manifest order to evaluate the paper checkpoints.
For new speech, run HTDemucs once and reuse the resulting 127 values for all
MN-P seeds and backends. If you already have no-vocals PCM16 WAVs, skip the
separator and call `extract_b2` directly. The M0 models only use the original
waveform.

For Table 1, [the feature workflow](features.md) computes B2-NV alongside
the original, vocals and cross-view descriptors. `mnp.splits` and
`mnp.small build` can select rows from that same B2-NV matrix for Tables 2
and 3. The Table 3 MN-S control needs frame-level residual WAVs. A pooled
vector cannot recover the underlying sequence.

## Local setup

Install the model and audio extras from the repository root.

```shell
python -m pip install -e ".[model,audio]"
```

The frontend was tested with Python 3.12, PyTorch and torchaudio 2.7.0,
Demucs 4.0.1, Julius 0.2.7, NumPy 1.26.4 and SoundFile 0.14.0. Install
matching PyTorch and torchaudio builds for the target CPU or GPU.

Get the [HTDemucs checkpoint](https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th)
from the [Demucs project](https://github.com/facebookresearch/demucs) and place
it in `models/demucs/` under its original name. The loader checks SHA-256
`8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4`
before deserialization. This is the single model used by `htdemucs.yaml`.
The loader works offline and only reads the `.th` file.

## One utterance

The detector consumes a mono, 16 kHz, 64,000-sample PCM16 WAV. The helper
`prepare_audio` averages channels, resamples to 16 kHz, takes the first four seconds
of long recordings and repeats short recordings before trimming. It saves the
result as PCM16 in memory. Check RMS ≥ 0.01 and peak ≥ 0.03 to match the paper's
energy filter. The detector has not been validated on arbitrary long-form or
low-energy signals.

```python
from pathlib import Path

import torch

from mnp.residual import extract_b2, separate
from mnp.separation import prepare_audio

device = "cuda" if torch.cuda.is_available() else "cpu"
original = prepare_audio(Path("utterance.wav")).to(device)
no_vocals = separate(original, Path("models/demucs"))
raw_features = extract_b2(no_vocals)
assert raw_features.shape == (1, 127)
```

Keep `original` for XLS-R. Pass `raw_features` to `Detector.scores`, which
applies that checkpoint's training mean and standard deviation. For multiple
batches, instantiate `mnp.separation.ResidualSeparator(model_dir)` once and
call it on each batch of shape `[B, 64000]`. The input device determines
where the neural network runs. Resampling and the PCM16 conversion run on CPU.

## Numerical protocol

1. Duplicate the mono channel and use the Demucs resampler to reach 44.1 kHz.
   Center and scale each stereo example by its mono reference. Run HTDemucs
   with a 7.8 s segment, split enabled, 0.25 overlap and zero random shifts.
2. Restore the original scale of each stem before summing drums, bass and
   other. Downmix vocals and the non-vocal sum separately, then use torchaudio
   to resample each to 16 kHz. If the larger peak exceeds 1, multiply both by
   0.999 divided by that peak. Quantize the non-vocal sum through a PCM16 WAV
   in memory. The result can retain speech and separation artifacts.
3. Apply a center-free 512-point STFT with a periodic 400-sample Hann window
   and 160-sample hop. For the 257 × 397 matrix, use power `abs(STFT)**2 + 1e-8`
   and natural logarithms. Each of the 0–2, 2–4 and 4–8 kHz bands excludes
   its upper bound. The spectral shape block uses all 257 bins.
4. Pool trajectories in the order mean, population standard deviation,
   minimum, maximum, 25th, 50th and 75th percentiles, and mean absolute first
   difference. Compute the local residual against a 5 × 5 average after
   reflection padding and flatten each band in frequency-major order.

| Columns (zero-based, inclusive) | Block | Width |
| --- | --- | ---: |
| 0–23 | Three band log-energy envelopes | 24 |
| 24–58 | Four log-energy contrasts and three correlations | 35 |
| 59–85 | First differences of envelopes and three correlations | 27 |
| 86–109 | Local log-power residuals by band | 24 |
| 110–126 | Spectral slope, flatness and mean power profile | 17 |

## Verification

Run `python -m pytest tests/test_residual.py` with the model, audio and test extras.
Set `MNP_DEMUCS_DIR` to the local weights directory to include the optional
separation test. The other tests use deterministic synthetic inputs.

On 24 archived residual WAVs, the 127 values matched the original extraction
code exactly on the same device. Compared with the historical feature matrix,
the largest absolute difference was 0.00000191 on CUDA and 0.000510 on CPU.
Recomputing separation introduces additional variation. On four original
utterances in a single CUDA batch, the regenerated residual differed by up to
three PCM16 steps from the cache. A few log-power extrema changed substantially,
with a maximum absolute raw feature difference of 2.877. These checks measure
frontend agreement only. Use the archived features to isolate detector
performance from changes in separation kernels, hardware and batch size.
