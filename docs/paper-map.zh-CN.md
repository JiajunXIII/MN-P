[English](paper-map.md) · **简体中文** · [返回中文 README](../README.zh-CN.md) · [逐文件说明](../README.zh-CN.md#文件树)

# 论文与源码对应清单

按[论文](https://arxiv.org/abs/2609.33375v1)的两张图、四个公式和三张表逐项定位。以下链接对应 0.2.2 源码。所有实验行都有新训练和评估路径。本版尚未执行全量原始录音转换和重新训练。历史数值与本次输入核验分别列出。

| 阶段 | 已提供内容 | 核验范围 |
| --- | --- | --- |
| 语料 | 官方标签 → 原始或定长音频 → 有序索引 | 已核对官方标签路径，合成音频测试覆盖转换。原始录音需另行取得。 |
| Table 1 | 6 类、12 项、12 个真假检测头和 12 个来源探针 | 使用归档矩阵和固定头重评，CUDA 下 36 项与归档值一致到小数点后九位。 |
| Table 2 | 4 个主系统及 4 个基线，各 3 个 seed | 24 份检测器权重均已在 39,996 条测试语音上复评。重建的 140,432 行输入包与原件逐字节一致。 |
| Table 3 | 3 个系统各 3 个 seed，含名单重建和权重保存 | MN-S 已评估 6,000 对原音与残差，9 个输入文件与原件一致。原协议未保存 M0、MN-P 的 6 份权重。 |
| 结果汇总 | [`collect.main`](../src/mnp/collect.py#L328) | 已从真实权重复评生成表 1 和表 2，历史 MN-S 单列。 |

优先使用[作者权重复评](../README.zh-CN.md#使用作者权重复评)。重新训练见[逐步运行清单](../README.zh-CN.md#逐步运行清单)和[外部文件说明](assets.md)。

## 方法与实验协议

| 论文位置 | 源码入口 | 实现范围 |
| --- | --- | --- |
| §1 图 1 · 单视图与双视图 | [`model.Head`](../src/mnp/model.py#L182) | M0 是对应的单视图对照。MN-P 增加残差投影和门控。图 1 展示的通用概念不限定为 M0。 |
| §4 图 2 · MN-P 架构 | [`weights.Encoder`](../src/mnp/weights.py#L36) · [`model.Head.forward`](../src/mnp/model.py#L197) · [`aasist.W2VAASISTBackend`](../src/mnp/aasist.py#L168) | 编码、融合和分类可运行。两张示意图的 PDF 和绘图源文件未随包提供。 |
| §4.1 公式 (1) · 分离 | [`separation.ResidualSeparator`](../src/mnp/separation.py#L107) · [`separation.separate`](../src/mnp/separation.py#L158) | HTDemucs 在 44.1 kHz 下分离，合并非人声轨，转回单声道 16 kHz。模型文件需另取。 |
| §4.1 公式 (2) · 汇聚 | [`residual.extract_b2`](../src/mnp/residual.py#L92) · [`residual._pool`](../src/mnp/residual.py#L67) · [`extract.process_batches`](../src/mnp/extract.py#L29) | 五组统计量的维度为 24、35、27、24、17，拼接为 127 维。支持批量提取和中断续跑。 |
| §4.1 · B2 标准化 | [`data.fit_stats`](../src/mnp/data.py#L106) · [`data.standardize`](../src/mnp/data.py#L114) | 主实验先拒绝非有限值，再从 train 拟合列均值与总体标准差。主模型的有效输入未触发缺失值填补。 |
| §4.2 · 分层 XLS-R 与 MoEF | [`weights.Encoder.forward`](../src/mnp/weights.py#L60) · [`model.LAYERS`](../src/mnp/model.py#L178) · [`model.TokenLevelMoEF`](../src/mnp/model.py#L40) | 从冻结的 XLS-R 选取十层输出，每层四个专家。第 24 层为每个 token 在 40 个专家中选择 Top-2。 |
| §4.2 公式 (3) · 门控权重 | [`model.B2FeatureEncoder`](../src/mnp/model.py#L107) · [`model.CrossViewGate.forward`](../src/mnp/model.py#L137) | 将 127 维残差投影至 1,024 维，再与语音 token 的均值一起计算两路 softmax 权重。 |
| §4.2 公式 (4) · 融合 | [`model.CrossViewGate · 融合`](../src/mnp/model.py#L167) | 将整段残差向量广播至 199 个时间步，再按两路权重相加。 |
| §5.1 · 数据与划分 | [`build_runtime.from_official`](../src/mnp/build_runtime.py#L94) · [`separation.prepare_audio`](../src/mnp/separation.py#L36) · [`prepare.main`](../src/mnp/prepare.py#L215) | 读取官方标签，制备或核对 4 秒 PCM16 WAV，按官方顺序重建索引。 |
| §5.1 · AUC、EER、fake miss | [`metrics.operating_point`](../src/mnp/metrics.py#L28) · [`metrics.evaluate`](../src/mnp/metrics.py#L55) | 用测试分数计算 AUC 和 EER。整体和 CU 的 fake miss 共用该次运行的 dev EER 阈值。 |
| §5.2 · 训练与选模 | [`train.Training`](../src/mnp/train.py#L27) · [`train.run`](../src/mnp/train.py#L154) · [`train.resume_run`](../src/mnp/train.py#L102) | 原主实验 AdamW、batch 8、最多 10 轮、patience 5。按 dev loss 选优，保留最佳检测器与续跑状态。 |

[音频制备与校验](preparation.md) · [残差计算细节](residual.md) · [训练、续跑和评估协议](experiments.md)

## 数据与行序

| 环节 | 源码 | 约束 |
| --- | --- | --- |
| 官方顺序 | [`build_runtime.parse_entry`](../src/mnp/build_runtime.py#L34) · [`build_runtime.from_official`](../src/mnp/build_runtime.py#L94) | 3 份 ASVspoof 2019 LA 协议和 11 份 Codecfake 标签。按英文协议纳入语料，跳过 LA_T_8509212。 |
| 音频定长 | [`build_runtime.prepare_clip`](../src/mnp/build_runtime.py#L129) · [`build_runtime.check_fixed`](../src/mnp/build_runtime.py#L110) | 声道取均值、重采样至 16 kHz，取开头或重复补齐至 64,000 点，保存为 PCM16。 |
| 能量筛选 | [`build_runtime.keep_clip`](../src/mnp/build_runtime.py#L102) · [`build_runtime.assign_ids`](../src/mnp/build_runtime.py#L145) · [`roster.load_runtime`](../src/mnp/roster.py#L63) | RMS ≥ 0.01 且峰值 ≥ 0.03。预筛索引保留 735 条弱信号或低能量样本，供 B6 使用。 |
| 对齐核对 | [`audit.audit`](../src/mnp/audit.py#L89) · [`audit.audit_selection`](../src/mnp/audit.py#L26) | 校验 12 个矩阵，并逐一比对两张检测表各划分和 seed 抽出的 B2 向量。 |

预筛 **519,876** 条，保留 519,141 条，train / dev / test 分别为 273,027 / 55,269 / 190,845。B6 投影使用预筛训练集 273,410 行。排除的 735 条包含 693 条 weak_signal 和 42 条 low_energy。

## 表 1 · 六类空间筛查

**实验动机。** 训练时未见的 codec 出现后，哪些线索仍有助于识别伪造？表 1 在统一读出协议下比较整体 EER 与 CU EER，用独立来源探针衡量闭集来源信息。归档中 B6 整体 EER 最低（4.843%），B2-NV 的 CU EER 最低（8.619%）。表 2 检验引入汇聚残差的增益，表 3 对比残差序列和汇聚残差。

| 候选 | 实现 | 维度与输入 |
| --- | --- | --- |
| B1 | [`features.acoustics.Lfcc`](../src/mnp/features/acoustics.py#L32) | 120 维 · LFCC 与差分 |
| B2-CB | [`features.crossband.crossband`](../src/mnp/features/crossband.py#L87) | 324 维 · 原波形，含 197 维分区对比 |
| B2-V / B2-NV | [`separation.ResidualSeparator.both`](../src/mnp/separation.py#L120) · [`residual.extract_b2`](../src/mnp/residual.py#L92) | 各 127 维 · 人声与非人声分量 |
| B2-XV | [`features.crossband.relation`](../src/mnp/features/crossband.py#L128) | 27 维 · 跨视图关系 |
| B3 | [`features.acoustics.phase_features`](../src/mnp/features/acoustics.py#L62) | 200 维 · 相位与群延迟 |
| B4 / B4-V / B4-NV | [`features.world.World.analyze`](../src/mnp/features/world.py#L30) · [`features.world.World.pooled`](../src/mnp/features/world.py#L46) | 各 189 维 · WORLD 声源和滤波器特征 |
| B4-XV | [`features.world.World.relation`](../src/mnp/features/world.py#L74) | 38 维 · 跨视图声源和滤波器关系 |
| B5 | [`features.codec.Codec`](../src/mnp/features/codec.py#L49) · [`features.codec.codebook_stats`](../src/mnp/features/codec.py#L18) | 72 维 · EnCodec 重建残差与码本统计 |
| B6 | [`features.hierarchy.bank_features`](../src/mnp/features/hierarchy.py#L86) · [`features.hierarchy.fit_projection`](../src/mnp/features/hierarchy.py#L223) | 12,363 → 256 维 · XLS-R 分层特征、训练集标准化与 PCA |

| 操作 | 实现 | 协议 |
| --- | --- | --- |
| 提取 | [`features.pipeline.run`](../src/mnp/features/pipeline.py#L354) · [`matrices.checked_matrix`](../src/mnp/matrices.py#L71) | 按原行序写入 float32 矩阵，记录索引、形状与摘要。 |
| 训练读出头 | [`fit_screening.fit_pair`](../src/mnp/fit_screening.py#L79) · [`readout.fit_transform`](../src/mnp/readout.py#L36) · [`readout.balanced_batches`](../src/mnp/readout.py#L75) · [`readout.train_linear`](../src/mnp/readout.py#L147) | 二元 BCE 与 12 类交叉熵。分组均衡采样加类别权重，seed 3407。 |
| 评估 | [`fit_screening.select_targets`](../src/mnp/fit_screening.py#L46) · [`screening.Probe.evaluate`](../src/mnp/screening.py#L134) · [`screening.macro_f1`](../src/mnp/screening.py#L40) | 整体 190,845 条，CU 48,603 条，闭集来源探针 36,486 条伪造样本。 |
| 固定读出头与分数 | [`screening.screen`](../src/mnp/screening.py#L181) · [`screen_replay.replay`](../src/mnp/screen_replay.py#L65) | 可选，用原读出头评估矩阵或用导出分数复算。 |

**已发表表格的标注。** 第二行写作 B2-XV，13.448% / 21.935% 对应 B2-CB。B2-XV 实际为 39.284% / 12.894%。见[完整 12 行](screening.md#results-and-correction)。汇总程序按实测整体 EER 排序，同时保留前六行和全表。

**三张表如何衔接。** 筛查用的 B6 将层级统计压缩至 256 维。主检测器直接读取 XLS-R 十层 token 并使用 MoEF，不读取 B6 的 PCA 矩阵。传给检测实验的是 B2-NV 汇聚特征。表 2 的 39,996 条测试语音全部来自表 1 测试集。F07 未参与梯度更新或 dev 选轮。若根据 CU 表现选择视图，两表使用了重叠的评估证据。B2-NV 的来源 F1 为 0.539，仅在论文展示的六行中最低，完整排序中还存在更低的值。

## 表 2 · 主实验和四个对比系统

八个系统都提供训练、checkpoint 评估和分数复算。每个系统对应 **3407、3411、3417** 三个 seed。train / dev / test 分别为 50,758 / 49,678 / 39,996 条。CU 含 4,444 条真实及 4,444 条伪造。按标签匹配训练与开发集、按分层配额选择测试集的实现见 [`splits.matched`](../src/mnp/splits.py#L63) · [`splits.proportional`](../src/mnp/splits.py#L29) · [`splits.select`](../src/mnp/splits.py#L89) · [`splits.write_inputs`](../src/mnp/splits.py#L116)。

| 系统 | 模型和优化 | 每个 seed 对应的外置历史检测器 |
| --- | --- | --- |
| MN-P-AASIST | [`model.Head`](../src/mnp/model.py#L182) · [`aasist.W2VAASISTBackend`](../src/mnp/aasist.py#L168) | `weights/mn-p-aasist-{seed}.safetensors` |
| MN-P-Nes2Net | [`model.Head`](../src/mnp/model.py#L182) · [`nes2net.Nes2NetClassifier`](../src/mnp/nes2net.py#L126) | `weights/mn-p-nes2net-{seed}.safetensors` |
| M0-AASIST | [`model.Head`](../src/mnp/model.py#L182) · [`aasist.W2VAASISTBackend`](../src/mnp/aasist.py#L168) | `weights/m0-aasist-{seed}.safetensors` |
| M0-Nes2Net | [`model.Head`](../src/mnp/model.py#L182) · [`nes2net.Nes2NetClassifier`](../src/mnp/nes2net.py#L126) | `weights/m0-nes2net-{seed}.safetensors` |
| FAD | [`baselines.models.FADRouter`](../src/mnp/baselines/models.py#L60) · [`baselines.models.feature_views`](../src/mnp/baselines/models.py#L34) | `baselines/fad-{seed}.safetensors` |
| W2V2-AASIST + CSAM | [`baselines.optimization.balanced_batches`](../src/mnp/baselines/optimization.py#L25) · [`baselines.optimization.sam_perturbation`](../src/mnp/baselines/optimization.py#L49) | `baselines/w2v2-aasist-csam-{seed}.safetensors` |
| XLS-R-SLS | [`baselines.models.SensitiveLayers`](../src/mnp/baselines/models.py#L94) · [`baselines.models.feature_views`](../src/mnp/baselines/models.py#L34) | `baselines/xls-r-sls-{seed}.safetensors` |
| W2V2-Nes2Net | [`baselines.models.Baseline`](../src/mnp/baselines/models.py#L118) · [`nes2net.Nes2NetClassifier`](../src/mnp/nes2net.py#L126) | `baselines/w2v2-nes2net-{seed}.safetensors` |

| 路径 | 入口 | 输入与输出 |
| --- | --- | --- |
| 四个主系统 | [`train.run`](../src/mnp/train.py#L154) · [`weights.load_head`](../src/mnp/weights.py#L135) · [`evaluate.run`](../src/mnp/evaluate.py#L72) | M0 使用名单和 WAV，MN-P 还需 127 维 B2。两者均使用冻结 XLS-R。 |
| 四个对比系统 | [`baselines.training.run_training`](../src/mnp/baselines/training.py#L256) · [`baselines.checkpoint.load_detector`](../src/mnp/baselines/checkpoint.py#L64) · [`baselines.evaluation.run_evaluation`](../src/mnp/baselines/evaluation.py#L127) | 双输出、同一划分，无需 B2。详见[层选择与 SAM](baselines.md)。 |
| 断点续跑 | [`checkpoint_io.commit_progress`](../src/mnp/checkpoint_io.py#L45) · [`checkpoint_io.committed_best`](../src/mnp/checkpoint_io.py#L27) | 按 dev loss 选最佳模型，用本地恢复记录校验选中权重。 |

相对 W2V2-AASIST + CSAM，整体 EER 从 5.986% 降到 2.744%，相对下降 54.2%。CU EER 从 15.692% 降到 6.136%，相对下降 60.9%。详见[参考值](../protocol/reference.csv)。

## 表 3 · 结构消融

每个 seed 的训练、开发、测试集分别为 2,000 / 1,000 / 2,000 条。CU 为 222 条真实和 222 条伪造。三个 seed 的 15,000 行对应 14,434 条不同录音。小样本实验使用各自的名单与权重。

| 步骤 | 实现 | 协议与历史文件 |
| --- | --- | --- |
| 生成与校验 | [`small.splits.rows_for`](../src/mnp/small/splits.py#L88) · [`small.build.build`](../src/mnp/small/build.py#L51) · [`small.verify.verify`](../src/mnp/small/verify.py#L40) | 核对 9 份划分文件，可选检查原音和残差音频。 |
| M0 | [`small.states.make_head`](../src/mnp/small/states.py#L73) · [`model.Head`](../src/mnp/model.py#L182) | 仅使用语音。历史分数可复算，原协议未保存权重。 |
| MN-S | [`ablation.extract_frames`](../src/mnp/ablation.py#L53) · [`ablation.FrameProjector`](../src/mnp/ablation.py#L104) · [`ablation.SequenceHead`](../src/mnp/ablation.py#L118) | 将 397 × 44 帧特征对齐到 199 个 token。三份原权重及对应测试名单外置。 |
| MN-P | [`small.batches.select_stats`](../src/mnp/small/batches.py#L18) · [`model.CrossViewGate.forward`](../src/mnp/model.py#L137) | 汇聚为 127 维，按各 seed 训练集估计标准化参数。有历史分数，原协议未保存权重。 |
| 三个模型训练 | [`small.training.train`](../src/mnp/small/training.py#L68) · [`small.states.save_best`](../src/mnp/small/states.py#L94) · [`small.states.restore`](../src/mnp/small/states.py#L168) | 新训练的 9 个任务会分别保存最佳检测器及续跑状态。 |
| 评估 | [`small.evaluation.evaluate`](../src/mnp/small/evaluation.py#L85) · [`ablation.score_split`](../src/mnp/ablation.py#L167) · [`replay.replay`](../src/mnp/replay.py#L105) | 可评估新权重、单独评估历史 MN-S，或复算三组历史预测分数。 |

历史缺口为 M0、MN-P 各 3 份 checkpoint。预测分数无法还原这 6 份权重，表 2 权重来自不同实验。详见[表 3 完整步骤](ablation.md)。

## 汇总与数值核对

| 任务 | 源码 | 说明 |
| --- | --- | --- |
| 手动清单 | [`recipe.steps`](../src/mnp/recipe.py#L183) · [`recipe.render`](../src/mnp/recipe.py#L221) | 生成 PowerShell 或 Bash 版 Markdown，不会执行命令。 |
| 新结果 | [`collect.screening`](../src/mnp/collect.py#L129) · [`collect.detectors`](../src/mnp/collect.py#L231) · [`collect.main`](../src/mnp/collect.py#L328) | 读取新评估报告，输出 CSV、Markdown 及来源记录。见[汇总说明](collect.md)。 |
| 历史分数 | [`screen_replay.calculate`](../src/mnp/screen_replay.py#L45) · [`replay.replay`](../src/mnp/replay.py#L105) · [`replay.compare`](../src/mnp/replay.py#L142) | 用两份外置分数文件复算三表。 |

[数值核对](experiments.md#metrics-and-paper-corrections)保留刊载值与归档复算值的差异。依次按刊载值 / 归档值列示。表 1 B2-CB 来源 F1 为 0.656 / 0.655。表 2 M0-AASIST 和 FAD 的 fake miss 分别为 14.702% / 14.701%、14.876% / 14.875%。表 3 M0 的 CU EER 为 34.830% / 34.835%。所有指标均先计算后舍入。

## 外置文件速查

[资产说明](assets.md)区分[原 24 个外置文件](../protocol/assets.sha256)、[补充的 23 个文件](../protocol/training-assets.sha256)、[12 个矩阵](../protocol/matrices.sha256)和[14 份官方标签与协议](../protocol/labels.sha256)。录音、第三方模型、检测器权重、拟合器与分数均在源码包之外。配套仓库为 [HF Model](https://huggingface.co/JiajunX/MN-P) 和 [HF Dataset](https://huggingface.co/datasets/JiajunX/MN-P-Reproduction)。后者的 `05-audio` 包含 8 个测试音频 ZIP。评估前先[校验并解压](checkpoints.md#assembled-layout)。见[第三方说明](../NOTICE.md)。
