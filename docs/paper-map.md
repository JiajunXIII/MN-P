**English** · [简体中文](paper-map.zh-CN.md) · [Back to README](../README.md) · [File tree](../README.md#repository-map)

# Paper-to-code checklist

This map follows the [paper](https://arxiv.org/abs/2609.33375v1). Each link points to the implementation in version 0.2.2. The source includes new training and evaluation paths for all rows. Fresh training and a complete raw-corpus rebuild have not been run for this release. The archived metrics and the checks below refer to different stages.

| Stage | What the release contains | Verification boundary |
| --- | --- | --- |
| Corpus | Official labels → raw or fixed audio → runtime order | Verified label route and synthetic audio conversion. Original recordings must be obtained separately. |
| Table 1 | 6 families, 12 candidates, 12 binary heads and 12 probes | Evaluated the archived matrices and heads. All 36 CUDA values match the original ranking to nine decimal places. |
| Table 2 | 4 main systems and 4 baselines × 3 seeds | All 24 detectors were tested on 39,996 WAVs. The original and rebuilt 140,432-row input bundles match. |
| Table 3 | 3 systems × 3 seeds with new split generation and checkpoint saving | All nine split files match. Re-evaluated MN-S on 6,000 pairs. Six original M0/MN-P heads were never saved. |
| Tables | [`collect.main`](../src/mnp/collect.py#L328) | Collected Tables 1–2 from real checkpoint evaluations. The historical MN-S report remains separate. |

Start with [checkpoint evaluation](../README.md#evaluate-checkpoints). For fresh training see [the manual run plan](../README.md#manual-run-plan) and [asset guide](assets.md).

## Method and protocol

| Paper location | Implementation | Scope |
| --- | --- | --- |
| §1 Figure 1 · one vs two views | [`model.Head`](../src/mnp/model.py#L182) | M0 is the controlled single-view comparison. MN-P adds the projected residual and gate. Figure 1 illustrates the wider design choice. |
| §4 Figure 2 · MN-P | [`weights.Encoder`](../src/mnp/weights.py#L36) · [`model.Head.forward`](../src/mnp/model.py#L197) · [`aasist.W2VAASISTBackend`](../src/mnp/aasist.py#L168) | Encoding, fusion and classification are executable. The two illustration PDFs and their drawing sources are outside the package. |
| §4.1 Eq. (1) · separation | [`separation.ResidualSeparator`](../src/mnp/separation.py#L107) · [`separation.separate`](../src/mnp/separation.py#L158) | Separate at 44.1 kHz, sum the non-vocal stems and return mono 16 kHz audio. Obtain HTDemucs weights separately. |
| §4.1 Eq. (2) · pooling | [`residual.extract_b2`](../src/mnp/residual.py#L92) · [`residual._pool`](../src/mnp/residual.py#L67) · [`extract.process_batches`](../src/mnp/extract.py#L29) | Five blocks of 24, 35, 27, 24 and 17 values make the 127-D vector. Batch extraction supports resuming. |
| §4.1 · B2 scaling | [`data.fit_stats`](../src/mnp/data.py#L106) · [`data.standardize`](../src/mnp/data.py#L114) | The main loader rejects non-finite features before fitting means and population standard deviations on train only. The valid inputs required no missing-value imputation. |
| §4.2 · hierarchical XLS-R and MoEF | [`weights.Encoder.forward`](../src/mnp/weights.py#L60) · [`model.LAYERS`](../src/mnp/model.py#L178) · [`model.TokenLevelMoEF`](../src/mnp/model.py#L40) | Ten layers from the frozen encoder supply four experts each. Layer 24 selects the global Top-2 experts per token. |
| §4.2 Eq. (3) · gate | [`model.B2FeatureEncoder`](../src/mnp/model.py#L107) · [`model.CrossViewGate.forward`](../src/mnp/model.py#L137) | Project 127 inputs to 1,024 channels. Combine the projection with the speech-token mean to compute two softmax weights. |
| §4.2 Eq. (4) · fusion | [`model.CrossViewGate · fusion`](../src/mnp/model.py#L167) | Broadcast the utterance vector across 199 positions and take the weighted sum of both views. |
| §5.1 · Audio and splits | [`build_runtime.from_official`](../src/mnp/build_runtime.py#L94) · [`separation.prepare_audio`](../src/mnp/separation.py#L36) · [`prepare.main`](../src/mnp/prepare.py#L215) | Read official labels, make or check 4 s PCM16 WAVs and recover the ordered roster. |
| §5.1 · AUC, EER and fake miss | [`metrics.operating_point`](../src/mnp/metrics.py#L28) · [`metrics.evaluate`](../src/mnp/metrics.py#L55) | Compute AUC and EER on test scores. Global and CU fake miss use the same development EER threshold for each run. |
| §5.2 · optimization | [`train.Training`](../src/mnp/train.py#L27) · [`train.run`](../src/mnp/train.py#L154) · [`train.resume_run`](../src/mnp/train.py#L102) | Use AdamW, batches of eight, up to ten epochs and patience five. Select the lowest dev loss and save a separate recovery state. |

[Prepare and verify audio](preparation.md) · [Residual computation](residual.md) · [Training and evaluation](experiments.md)

## Corpus and row identities

| Step | Source | Check |
| --- | --- | --- |
| Official order | [`build_runtime.parse_entry`](../src/mnp/build_runtime.py#L34) · [`build_runtime.from_official`](../src/mnp/build_runtime.py#L94) | 3 ASVspoof 2019 LA protocols and 11 Codecfake labels. Exclude LA_T_8509212 and keep the English protocol. |
| Audio preparation | [`build_runtime.prepare_clip`](../src/mnp/build_runtime.py#L129) · [`build_runtime.check_fixed`](../src/mnp/build_runtime.py#L110) | Average channels, resample to 16 kHz, crop from the start or repeat to 64,000 samples, and store PCM16. |
| Energy filter | [`build_runtime.keep_clip`](../src/mnp/build_runtime.py#L102) · [`build_runtime.assign_ids`](../src/mnp/build_runtime.py#L145) · [`roster.load_runtime`](../src/mnp/roster.py#L63) | RMS ≥ 0.01 and peak ≥ 0.03. Keep 735 rejected rows in the pre-filter order for B6. |
| Alignment | [`audit.audit`](../src/mnp/audit.py#L89) · [`audit.audit_selection`](../src/mnp/audit.py#L26) | Validate all 12 matrices and compare the selected B2 rows for every split and seed. |

The full roster has **519,876** rows. The 519,141 retained rows split into 273,027 / 55,269 / 190,845. B6 alone fits its projection on 273,410 pre-filter training rows. The 735 exclusions comprise 693 weak-signal and 42 low-energy records.

## Table 1 · Representation screening

**Motivation.** Which cues still identify fakes when a codec was absent from training? Compare pooled and CU EER under the same readout protocol. The separate source probe measures how much closed-set source information each representation retains. B6 ranks first overall (4.843% EER). B2-NV has the lowest CU EER (8.619%) in the archive. Tables 2 and 3 test adding the pooled residual and compare it with a residual sequence.

| Candidate | Code | Dimensions and input |
| --- | --- | --- |
| B1 | [`features.acoustics.Lfcc`](../src/mnp/features/acoustics.py#L32) | 120 · LFCC and differences |
| B2-CB | [`features.crossband.crossband`](../src/mnp/features/crossband.py#L87) | 324 · original waveform, including 197 region contrasts |
| B2-V / B2-NV | [`separation.ResidualSeparator.both`](../src/mnp/separation.py#L120) · [`residual.extract_b2`](../src/mnp/residual.py#L92) | 127 each · vocal and no-vocals stems |
| B2-XV | [`features.crossband.relation`](../src/mnp/features/crossband.py#L128) | 27 · relationships across views |
| B3 | [`features.acoustics.phase_features`](../src/mnp/features/acoustics.py#L62) | 200 · phase and group delay |
| B4 / B4-V / B4-NV | [`features.world.World.analyze`](../src/mnp/features/world.py#L30) · [`features.world.World.pooled`](../src/mnp/features/world.py#L46) | 189 each · WORLD source–filter cues |
| B4-XV | [`features.world.World.relation`](../src/mnp/features/world.py#L74) | 38 · cross-view source–filter relations |
| B5 | [`features.codec.Codec`](../src/mnp/features/codec.py#L49) · [`features.codec.codebook_stats`](../src/mnp/features/codec.py#L18) | 72 · EnCodec residual and codebook statistics |
| B6 | [`features.hierarchy.bank_features`](../src/mnp/features/hierarchy.py#L86) · [`features.hierarchy.fit_projection`](../src/mnp/features/hierarchy.py#L223) | 12,363 → 256 · XLS-R banks, training scaler and PCA |

| Operation | Code | Protocol |
| --- | --- | --- |
| Extraction | [`features.pipeline.run`](../src/mnp/features/pipeline.py#L354) · [`matrices.checked_matrix`](../src/mnp/matrices.py#L71) | Write float32 matrices and record runtime, shape and SHA-256. |
| Readouts | [`fit_screening.fit_pair`](../src/mnp/fit_screening.py#L79) · [`readout.fit_transform`](../src/mnp/readout.py#L36) · [`readout.balanced_batches`](../src/mnp/readout.py#L75) · [`readout.train_linear`](../src/mnp/readout.py#L147) | Binary BCE and 12-way cross-entropy. Balanced groups and class weights. Seed 3407. |
| Evaluation | [`fit_screening.select_targets`](../src/mnp/fit_screening.py#L46) · [`screening.Probe.evaluate`](../src/mnp/screening.py#L134) · [`screening.macro_f1`](../src/mnp/screening.py#L40) | 190,845 pooled, 48,603 CU and 36,486 closed-set fakes. |
| Fixed heads and scores | [`screening.screen`](../src/mnp/screening.py#L181) · [`screen_replay.replay`](../src/mnp/screen_replay.py#L65) | Alternative checks of the original heads or exported score arrays. |

**Published label.** The second row printed as B2-XV has B2-CB values (13.448% pooled, 21.935% CU). B2-XV itself measures 39.284% and 12.894%. See the [twelve candidates](screening.md#results-and-correction). The collector sorts by measured pooled EER and keeps the first six plus a full table.

**How the tables connect.** B6 compresses layer statistics to 256 dimensions for screening. The main detector reads ten XLS-R token sequences and runs MoEF directly. Only the pooled B2-NV matrix transfers to the detector inputs. All 39,996 Table 2 test clips occur in the Table 1 test set. F07 is absent from gradient updates and development selection. If CU results informed view selection, the two tables share evaluation evidence. The B2-NV source F1 of 0.539 is the lowest among the six printed rows, with lower values elsewhere in the full ranking.

## Table 2 · Main systems and baselines

All eight systems support training, checkpoint evaluation and score replay for seeds **3407, 3411, 3417**. The roster contains 50,758 train, 49,678 dev and 39,996 test examples. CU uses 4,444 real and 4,444 fake examples. Select train/dev matches within each label and use the frozen test quotas with [`splits.matched`](../src/mnp/splits.py#L63) · [`splits.proportional`](../src/mnp/splits.py#L29) · [`splits.select`](../src/mnp/splits.py#L89) · [`splits.write_inputs`](../src/mnp/splits.py#L116).

| System | Model and optimization | Original external detector per seed |
| --- | --- | --- |
| MN-P-AASIST | [`model.Head`](../src/mnp/model.py#L182) · [`aasist.W2VAASISTBackend`](../src/mnp/aasist.py#L168) | `weights/mn-p-aasist-{seed}.safetensors` |
| MN-P-Nes2Net | [`model.Head`](../src/mnp/model.py#L182) · [`nes2net.Nes2NetClassifier`](../src/mnp/nes2net.py#L126) | `weights/mn-p-nes2net-{seed}.safetensors` |
| M0-AASIST | [`model.Head`](../src/mnp/model.py#L182) · [`aasist.W2VAASISTBackend`](../src/mnp/aasist.py#L168) | `weights/m0-aasist-{seed}.safetensors` |
| M0-Nes2Net | [`model.Head`](../src/mnp/model.py#L182) · [`nes2net.Nes2NetClassifier`](../src/mnp/nes2net.py#L126) | `weights/m0-nes2net-{seed}.safetensors` |
| FAD | [`baselines.models.FADRouter`](../src/mnp/baselines/models.py#L60) · [`baselines.models.feature_views`](../src/mnp/baselines/models.py#L34) | `baselines/fad-{seed}.safetensors` |
| W2V2-AASIST + CSAM | [`baselines.optimization.balanced_batches`](../src/mnp/baselines/optimization.py#L25) · [`baselines.optimization.sam_perturbation`](../src/mnp/baselines/optimization.py#L49) | `baselines/w2v2-aasist-csam-{seed}.safetensors` |
| XLS-R-SLS | [`baselines.models.SensitiveLayers`](../src/mnp/baselines/models.py#L94) · [`baselines.models.feature_views`](../src/mnp/baselines/models.py#L34) | `baselines/xls-r-sls-{seed}.safetensors` |
| W2V2-Nes2Net | [`baselines.models.Baseline`](../src/mnp/baselines/models.py#L118) · [`nes2net.Nes2NetClassifier`](../src/mnp/nes2net.py#L126) | `baselines/w2v2-nes2net-{seed}.safetensors` |

| Path | Source | Data and output |
| --- | --- | --- |
| Main systems | [`train.run`](../src/mnp/train.py#L154) · [`weights.load_head`](../src/mnp/weights.py#L135) · [`evaluate.run`](../src/mnp/evaluate.py#L72) | M0 needs WAVs and a manifest. MN-P also needs 127-D B2. Each uses a frozen XLS-R. |
| Comparisons | [`baselines.training.run_training`](../src/mnp/baselines/training.py#L256) · [`baselines.checkpoint.load_detector`](../src/mnp/baselines/checkpoint.py#L64) · [`baselines.evaluation.run_evaluation`](../src/mnp/baselines/evaluation.py#L127) | Two logits, matched split, no pooled B2. See [feature choices and SAM](baselines.md). |
| Recovery | [`checkpoint_io.commit_progress`](../src/mnp/checkpoint_io.py#L45) · [`checkpoint_io.committed_best`](../src/mnp/checkpoint_io.py#L27) | Choose the best dev loss. Verify the selected weights against the local recovery state. |

The relative EER reductions against W2V2-AASIST + CSAM are 54.2% overall (5.986 → 2.744) and 60.9% on CU (15.692 → 6.136). [Reference rates](../protocol/reference.csv).

## Table 3 · Structural ablation

Each seed has 2,000 / 1,000 / 2,000 train, dev and test observations. Its CU subset has 222 real and 222 fake clips. The combined 15,000 selected rows correspond to 14,434 distinct recordings. These seed-specific experiments have their own splits and weights.

| Step | Source | Protocol and historical availability |
| --- | --- | --- |
| Build and check | [`small.splits.rows_for`](../src/mnp/small/splits.py#L88) · [`small.build.build`](../src/mnp/small/build.py#L51) · [`small.verify.verify`](../src/mnp/small/verify.py#L40) | Verify nine split files and optionally check both WAV trees. |
| M0 | [`small.states.make_head`](../src/mnp/small/states.py#L73) · [`model.Head`](../src/mnp/model.py#L182) | Speech only. Archived scores, no saved original checkpoint. |
| MN-S | [`ablation.extract_frames`](../src/mnp/ablation.py#L53) · [`ablation.FrameProjector`](../src/mnp/ablation.py#L104) · [`ablation.SequenceHead`](../src/mnp/ablation.py#L118) | Align 397 × 44 features to 199 tokens. Original weights and test lists remain available separately. |
| MN-P | [`small.batches.select_stats`](../src/mnp/small/batches.py#L18) · [`model.CrossViewGate.forward`](../src/mnp/model.py#L137) | Pool to 127 dimensions. Estimate scaling on each seed’s train set. Archived scores, no saved original checkpoint. |
| Fit all three | [`small.training.train`](../src/mnp/small/training.py#L68) · [`small.states.save_best`](../src/mnp/small/states.py#L94) · [`small.states.restore`](../src/mnp/small/states.py#L168) | All nine fresh runs save their own best detector and local recovery state. |
| Evaluate | [`small.evaluation.evaluate`](../src/mnp/small/evaluation.py#L85) · [`ablation.score_split`](../src/mnp/ablation.py#L167) · [`replay.replay`](../src/mnp/replay.py#L105) | Evaluate new weights, use the archived MN-S route or replay all archived scores. |

The six missing historical M0 and MN-P checkpoints cannot be recovered from the scores. Table 2 weights correspond to different data. See [the full Table 3 procedure](ablation.md).

## Outputs and numerical checks

| Task | Code | Evidence |
| --- | --- | --- |
| Manual plan | [`recipe.steps`](../src/mnp/recipe.py#L183) · [`recipe.render`](../src/mnp/recipe.py#L221) | Generate Markdown for PowerShell or Bash. It cannot launch a job. |
| New results | [`collect.screening`](../src/mnp/collect.py#L129) · [`collect.detectors`](../src/mnp/collect.py#L231) · [`collect.main`](../src/mnp/collect.py#L328) | Read new evaluation reports. Write CSV, Markdown and input provenance. [Guide](collect.md). |
| Archived scores | [`screen_replay.calculate`](../src/mnp/screen_replay.py#L45) · [`replay.replay`](../src/mnp/replay.py#L105) · [`replay.compare`](../src/mnp/replay.py#L142) | Recompute Table 1 and Tables 2–3 from the two external score arrays. |

The [numerical comparison](experiments.md#metrics-and-paper-corrections) retains these differences between print and archive. Table 1 B2-CB source F1 is 0.656 / 0.655. Table 2 fake miss is 14.702% / 14.701% for M0-AASIST and 14.876% / 14.875% for FAD. Table 3 M0 CU EER is 34.830% / 34.835%. Metrics are computed before rounding.

## External files

The [asset guide](assets.md) distinguishes [24 original assets](../protocol/assets.sha256), [23 supplemental files](../protocol/training-assets.sha256), [12 matrices](../protocol/matrices.sha256) and [14 official label files](../protocol/labels.sha256). No recordings, third-party models, detector weights, fitted estimators or scores are included in the source archive. See the [Model](https://huggingface.co/JiajunX/MN-P) and [Dataset](https://huggingface.co/datasets/JiajunX/MN-P-Reproduction) repositories. The Dataset includes eight `05-audio` test archives. [Prepare the downloaded files](checkpoints.md#assembled-layout) before evaluation. [Third-party terms](../NOTICE.md).
