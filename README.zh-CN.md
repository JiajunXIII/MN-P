[English](README.md) · **简体中文**

# MN-P · Codec 迁移下的语音深度伪造检测

[论文](https://arxiv.org/abs/2609.33375) · [模型权重](https://huggingface.co/JiajunX/MN-P) · [数据与音频](https://huggingface.co/datasets/JiajunX/MN-P-Reproduction) · [论文与代码对应表](docs/paper-map.zh-CN.md) · [文件树](#文件树)

MN-P 将冻结 XLS-R 的语音表示与非人声残差的 127 维统计量融合。论文表 2 的 MN-P-AASIST 在三个 seed 上的平均**整体 EER 为 2.744%**，**未见 codec（CU）EER 为 6.136%**。

**建议先用原 checkpoint 复评。** 两个 Hugging Face 仓库配套提供权重、原特征矩阵、测试名单和 8 个音频压缩包，无需重训、拟合 PCA 或重新分离。原权重覆盖表 1、表 2 全部系统和表 3 的 MN-S。表 3 的 M0、MN-P 各 3 份历史权重未保存，这两行通过[历史分数复算](#复算历史分数)核对。

**获取与使用。** 链接和命令对应 0.2.2 版，仓库发布且取得访问权限后可用。所有数据仅供非商业学术研究和论文实验复现。下载前请阅读[科研用途及版权声明](#科研用途版权与联系)。

## 使用作者权重复评

### 1. 下载代码，安装环境

```sh
git clone https://github.com/JiajunXIII/MN-P.git
cd MN-P
uv venv --seed --python 3.10
```

在 Bash 中用 `source .venv/bin/activate` 激活环境，在 PowerShell 中用 `.\.venv\Scripts\Activate.ps1`。支持 Python 3.10–3.12。以下示例使用 CUDA 12.8。只用 CPU 时请装[匹配的 PyTorch](https://pytorch.org/get-started/locally/)，并把 `--device cuda` 改为 `--device cpu`。

```sh
uv pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install -e ".[model]" "huggingface_hub[cli]>=0.34,<1"
uv pip check
```

### 2. 下载权重、特征矩阵和处理后的测试音频

使用 [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli)。如果访问需要登录，先执行 `hf auth login`。三个下载目录应分开。前两条下载 MN-P 的 9.872 GB 载荷，第三条从上游获取指定版本的两个 XLS-R 文件。建议为下载和解压预留约 25 GB，另留环境与输出空间。

```sh
hf download JiajunX/MN-P --repo-type model --local-dir downloads/model
hf download JiajunX/MN-P-Reproduction --repo-type dataset --local-dir downloads/dataset
hf download facebook/wav2vec2-xls-r-300m config.json pytorch_model.bin --revision 1a640f32ac3e39899438a2931f9924c02f080a54 --local-dir models/xlsr
```

| 分组 | 内容 | 净大小 |
| --- | --- | ---: |
| `01-model` | 表 2 的 24 份检测器与表 3 的 3 份 MN-S 权重 | 1.282 GB |
| `02-scores` | 历史预测分数及来源混淆计数 | 11.73 MB |
| `03-evaluation` | 12 个矩阵、24 个线性头的合并文件、B2 缓存及名单 | 3.940 GB |
| `04-training` | 索引、排除名单、小样本训练输入 | 57.71 MB |
| `05-audio` | 8 个 ZIP，含 43,538 条定长测试原音和 5,888 条非人声残差 | 4.581 GB |

只需主结果时，可按[精简下载说明](docs/checkpoints.md#selective-downloads)跳过其他权重和完整筛查矩阵。

### 3. 校验并解压

```sh
python tools/prepare_release.py --model-dir downloads/model --dataset-dir downloads/dataset --root .
python tools/evaluate_checkpoints.py --task all --check-only
```

[准备工具](tools/prepare_release.py)按 [Model](protocol/hf-model.sha256) 和 [Dataset](protocol/hf-dataset.sha256) 清单核对 SHA-256，解压 8 个音频包并逐条校验 WAV，将文件还原到 `assets/` 和 `data/`。同内容文件可复用，遇到冲突停止，不会覆盖原件。第二条检查评估输入和编码器。两条命令均不训练模型。详见[解压后结构](docs/checkpoints.md#assembled-layout)。

### 4. 加载原权重并生成结果

```sh
python tools/evaluate_checkpoints.py --task all --device cuda --output runs/checkpoints
```

在 `runs/checkpoints/tables/tables.md` 查看表 1 和表 2，在 `runs/checkpoints/mn-s.json` 查看表 3 MN-S。每次请使用新输出目录。若只评估 MN-P-AASIST 的三份权重，改用下面一条。

```sh
python tools/evaluate_checkpoints.py --task mn-p-aasist --device cuda --output runs/mn-p-aasist
```

主结果位于 `runs/mn-p-aasist/main/metrics.json`。表 2 共 39,996 条测试语音，CU 子集有 8,888 条。分别计算 3407、3411、3417 三个 seed 的指标，再取均值和舍入。开发集阈值附近的判定可能受浮点差异影响。

| MN-P-AASIST（%） | AUC | EER | Fake miss | CU EER | CU fake miss |
| --- | ---: | ---: | ---: | ---: | ---: |
| 论文刊载值 | 99.638 | 2.744 | 6.890 | 6.136 | 27.903 |
| [原权重复评](docs/experiments.md#independent-checkpoint-check) | 99.638 | 2.745 | 6.883 | 6.136 | 27.865 |

也可以单独选择 `table1`、`table2` 或 `table3-mns`。参见[复评清单](docs/checkpoints.md)和[逐指标对照](protocol/checkpoint_results.csv)。两个辅助工具随源码、ZIP 和 sdist 分发。仅装 wheel 时用[各评估模块](docs/checkpoints.md#individual-evaluators)。

## 复算历史分数

第 3 步完成后即可使用两个分数文件。以下 NumPy 命令只复算三表历史数值，不运行模型。若仅需这条路线，见[只下载 11.73 MB 分数包](docs/checkpoints.md#selective-downloads)。

```sh
python -m mnp.screen_replay assets/scores/screening.npz
python -m mnp.replay assets/scores/scores.npz --by-seed
```

表 1 第二行标为 B2-XV 的 13.448% / 21.935% 对应 B2-CB。实际 B2-XV 为 39.284% / 12.894%。详见[完整排序](docs/screening.md#results-and-correction)。

## 运行环境

[Windows 复核环境](protocol/windows-py310-cu128.txt)和[原始训练环境](docs/assets.md#environment)记录了各自的软件版本。重新处理原音和提取特征时安装完整的 [requirements.txt](requirements.txt)。上方权重复评只需模型依赖。

## 逐步运行清单

### 可选路线 · 从公开原始语料开始

1. 从 [ASVspoof 2019 官方数据库](https://datashare.ed.ac.uk/handle/10283/3336)下载 `LA.zip`，解压到 `raw/LA/`，保留三份 CM 协议和 train、dev、eval 的 FLAC 目录。
2. 按 [Codecfake 官方索引](https://github.com/xieyuankun/Codecfake)下载[标签和训练集第一部分](https://zenodo.org/records/13838106)、[第二部分](https://zenodo.org/records/13841652)、[第三部分](https://zenodo.org/records/13853860)、[开发集](https://zenodo.org/records/13841216)、[C1–C6 和 A1–A2](https://zenodo.org/records/13838823) 及 [C7](https://zenodo.org/records/11125029)。英文实验不使用 A3。
3. 将同一数据集的分卷放在一起。用 7-Zip 等支持分卷 ZIP 的工具打开 `train_split.zip`（须有 `.z01` 至 `.z16`）和 `dev_split.zip`（须有 `.z01`、`.z02`）。另解压标签和各测试子集。整理成 `raw/Codecfake/label/`、`train/`、`dev/`、`test/{C1…C7,A1,A2}/`。保持原文件名与协议顺序，避免多套一层目录。

对照[原始语料目录树](docs/preparation.md#prepare-from-original-corpora)。只需预处理时，在新的 `rebuild/` 目录执行以下命令，读取协议、生成定长 WAV 并恢复索引，不训练模型。

```sh
uv pip install -r requirements.txt
python tools/verify_assets.py raw --manifest protocol/labels.sha256
python -m mnp.build_runtime --asvspoof-la raw/LA --codecfake raw/Codecfake --audio rebuild/fixed_4s_16k --output rebuild/splits/runtime.csv --workers 4
```

要从头复现实验，请先安装完整依赖并取得 [HTDemucs、EnCodec 和 XLS-R](docs/features.md#files-and-dependencies)。下方命令只生成 Markdown。若已完成上面的预处理，从清单第 2 步开始。否则从第 1 步开始。特征提取包含在 273,410 条预筛训练样本上拟合 B6。接下来的步骤会**实际训练**表 1 的读出头、表 2 的 24 个检测器和表 3 的 9 个模型。`05-audio` 只有测试子集，无法替代 519,876 条全量输入。

```sh
python -m mnp.recipe --start raw --data rebuild --runs runs/rebuild --output private/plan-raw.md
```

分阶段说明见[语料准备](docs/preparation.md)、[特征](docs/features.md)、[筛查](docs/screening.md)、[主实验](docs/experiments.md)、[对比模型](docs/baselines.md)、[消融](docs/ablation.md)与[汇总](docs/collect.md)。本版未重新执行全量训练。

## 科研用途、版权与联系

本项目提供的所有数据**仅供非商业学术研究及论文实验复现使用**。原始录音、标注及相关权利归各自权利人所有。使用者须遵守两个原始数据集的许可协议。本声明不改变上游条款，也不表示已取得加工材料的再分发授权。

- **ASVspoof 2019 LA**。J. Yamagishi 等，[ASVspoof 2019 Challenge 数据库](https://doi.org/10.7488/ds/2555)，爱丁堡大学，2019。相关论文为 M. Todisco 等，[ASVspoof 2019: Future Horizons in Spoofed and Fake Audio Detection](https://doi.org/10.21437/Interspeech.2019-2249)，Interspeech 2019。[Open Data Commons Attribution 数据库许可](https://datashare.ed.ac.uk/server/api/core/bitstreams/60c7de6d-37d3-45c1-b52e-9f18b0338e47/content)针对数据库权利，单条录音可能另有权利限制。
- **Codecfake**。Y. Xie 等，[The Codecfake Dataset and Countermeasures for the Universally Detection of Deepfake Audio](https://doi.org/10.1109/TASLPRO.2025.3525966)，IEEE TASLP，第 33 卷，386–400 页，2025。[官方发布记录](https://zenodo.org/records/13838106)标明 [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)，要求署名、非商业使用，限制分享演绎材料。不能据此推定已经获准分发经过加工的录音或分离音轨。

音频来自上述两套公开数据集。处理包括转单声道、按需重采样至 16 kHz、截取或循环补足 4 秒并保存为 PCM16 WAV。另用 HTDemucs 做声源分离，生成 MN-S 使用的非人声残差。测试包包含定长语音及对应的残差子集。

如相关权利人认为某项内容侵权，请联系**第一联系人 Jiajun Xu**，邮箱 [jiajunx.cv@gmail.com](mailto:jiajunx.cv@gmail.com)，并提供相关文件及说明。我们会及时核实，视情况删除相应内容。科研用途和删除声明均不构成再分发授权。

## 文件树

以下为 GitHub 源码仓库逐文件说明。下载和生成的输入不纳入版本控制。

```text
MN-P/
├── README.md                           # 英文入口、安装和复现命令
├── README.zh-CN.md                     # 中文入口、安装和复现命令
├── requirements.txt                    # 安装模型、音频和六类空间提取依赖
├── pyproject.toml                      # 声明 Python 版本、依赖分组、打包和命令入口
├── MANIFEST.in                         # 定义 sdist 随附的文档、协议和测试
├── CITATION.cff                        # 软件与论文的机器可读引用
├── LICENSE                             # 自有代码的 MIT + NO CLAUDE 1.0 条款
├── NOTICE.md                           # 第三方代码来源、数据条款及分发边界
├── .gitattributes                      # 统一换行符，标记权重和数组为二进制
├── .gitignore                          # 排除本地数据、权重、运行结果与环境
├── src/mnp/
│   ├── __init__.py                     # 包初始化，避免导入时加载 GPU 依赖
│   ├── __main__.py                     # 把 python -m mnp 转交单条推理入口
│   ├── aasist.py                       # 图注意力、图池化与 AASIST 后端
│   ├── ablation.py                     # 表 3 的 MN-S 帧特征、时间对齐与推理
│   ├── audit.py                        # 逐行核对两套实验输入与完整矩阵的对应关系
│   ├── build_runtime.py                # 从标签和音频或排除名单重建完整索引
│   ├── checkpoint_io.py                # 校验最佳权重和恢复记录的一致性
│   ├── cli.py                          # 对录音或清单中的一条样本打分
│   ├── collect.py                      # 检查新评估报告、逐 seed 结果和三张表
│   ├── data.py                         # 读取划分、校验输入、拟合训练集 B2 统计量
│   ├── evaluate.py                     # 评估表 2 主模型并计算三个 seed 的均值
│   ├── extract.py                      # 批量提取 B2，校验并续算缓存
│   ├── fit_screening.py                # 表 1 线性真假检测头和来源探针的训练入口
│   ├── matrices.py                     # 检查矩阵摘要、行序及提取状态
│   ├── metrics.py                      # 计算 ROC、EER、AUC 和假音频漏检率
│   ├── model.py                        # 实现 MoEF、双视图门控并组装 MN-P 与 M0
│   ├── nes2net.py                      # 嵌套 TDNN 与 Nes2Net 分类后端
│   ├── prepare.py                      # 按官方标签制备 WAV，校验分组 PCM 摘要
│   ├── protocol.py                     # 共享 seed、系统名、维度和划分指纹
│   ├── readout.py                      # 训练集缺失值处理、CSAM 采样与线性分类
│   ├── recipe.py                       # 只生成逐步命令清单，不执行实验
│   ├── replay.py                       # 复算表 2、表 3，核对论文与历史值
│   ├── residual.py                     # 将残差频谱汇聚为 127 维 B2 特征
│   ├── roster.py                       # 将预筛行号映射到保留样本 ID
│   ├── run_info.py                     # 记录随机种子、软件环境与运行配置
│   ├── screen_replay.py                # 用分数和混淆矩阵复算表 1
│   ├── screening.py                    # 用固定读出头评估 12 个候选表示
│   ├── separation.py                   # 定长、重采样并用 HTDemucs 分离残差
│   ├── splits.py                       # 按原协议抽取表 2 名单及对齐的 B2 缓存
│   ├── train.py                        # 表 2 主模型 M0 和 MN-P 的训练与恢复
│   ├── weights.py                      # 加载冻结 XLS-R，保存和校验检测器权重
│   ├── baselines/
│   │   ├── __init__.py                 # 表 2 四个对比系统子包入口
│   │   ├── __main__.py                 # 对比系统训练与评估命令
│   │   ├── checkpoint.py               # 双输出权重和批次级恢复
│   │   ├── evaluation.py               # 共享编码结果并逐 seed 评估
│   │   ├── models.py                   # FAD、CSAM、SLS 与 Nes2Net 的层选择和模型
│   │   ├── optimization.py             # 加权交叉熵、域均衡采样和 SAM
│   │   └── training.py                 # 对比系统训练、验证和早停
│   ├── features/
│   │   ├── __init__.py                 # 六类特征提取子包入口
│   │   ├── __main__.py                 # 选择提取范围或只读预检
│   │   ├── acoustics.py                # B1 LFCC 和 B3 相位与群延迟
│   │   ├── codec.py                    # B5 EnCodec 码本与重建残差
│   │   ├── crossband.py                # B2 原波形跨频带和跨视图描述量
│   │   ├── hierarchy.py                # B6 分层 XLS-R、标准化与 PCA-256
│   │   ├── pipeline.py                 # 按各阶段行序生成六类空间的 12 个矩阵
│   │   ├── stems.py                    # 保存和校验 MN-S 所需的残差音频
│   │   ├── storage.py                  # 矩阵分批写入、元数据和续跑校验
│   │   └── world.py                    # B4 WORLD 声源、滤波器及跨视图关系
│   └── small/
│       ├── __init__.py                 # 表 3 消融实验子包入口
│       ├── __main__.py                 # 构建、检查、训练或评估小样本实验
│       ├── batches.py                  # 读取原波形、帧级残差或汇聚特征
│       ├── build.py                    # 选择小样本 B2 行或从残差音频重新提取
│       ├── evaluation.py               # 评估新训练的 M0、MN-S 和 MN-P
│       ├── splits.py                   # 按 seed 复原配额、名单及输入指纹
│       ├── states.py                   # 小样本模型构建、权重与恢复状态
│       ├── training.py                 # 表 3 三个模型的训练与验证集选优
│       └── verify.py                   # 检查三份划分、特征摘要和 WAV 文件头
├── docs/
│   ├── ablation.md                     # 表 3 抽样、训练和历史 MN-S 评估
│   ├── assets.md                       # 安装方案、模型来源与文件校验
│   ├── baselines.md                    # 表 2 四个对比系统的训练和评估协议
│   ├── checkpoints.md                  # 原权重所需文件、测试语音子集和分表命令
│   ├── collect.md                      # 新评估结果的检查和三表汇总
│   ├── experiments.md                  # 主模型、训练协议及跨机数值对照
│   ├── features.md                     # B1–B6 提取、残差保留和 B6 PCA
│   ├── paper-map.md                    # 英文论文与代码对应清单
│   ├── paper-map.zh-CN.md              # 中文论文与代码对应清单
│   ├── preparation.md                  # 原始语料、定长 WAV、名单及能量筛查
│   ├── residual.md                     # HTDemucs 设置与 B2 五组特征的定义
│   └── screening.md                    # 12 组线性头的训练、评估和表 1 标注核对
├── protocol/
│   ├── assets.sha256                   # 24 个外置文件的 SHA-256 校验值
│   ├── checkpoint_results.csv          # 论文刊载值、历史复算值及固定权重复评值
│   ├── hf-dataset.sha256               # HF Dataset 中的载荷及逐条 WAV 清单的摘要
│   ├── hf-model.sha256                 # HF Model 中 27 个权重文件的路径和摘要
│   ├── labels.sha256                   # 14 份官方协议和标签的原件摘要
│   ├── matrices.sha256                 # 12 个归档完整特征矩阵的摘要
│   ├── reference.csv                   # 表 2、表 3 的论文值及历史复算值
│   ├── training-assets.sha256          # 划分、基线和消融共 23 个文件的摘要
│   └── windows-py310-cu128.txt         # Windows 验证环境的依赖版本快照
├── tests/
│   ├── conftest.py                     # 默认跳过拟合和参数更新测试
│   ├── test_ablation.py                # 验证 MN-S 维度、前向计算和文件完整性
│   ├── test_assets.py                  # 检查缺失、损坏的资产及不安全路径
│   ├── test_audit.py                   # 识别行错位和矩阵摘要冲突
│   ├── test_baselines.py               # 对比系统的层选择、采样及恢复
│   ├── test_build_runtime.py           # 官方顺序、纳入条件和音频处理路径
│   ├── test_checkpoint_entry.py        # 模拟检查离线预检和评估调用，不启动模型
│   ├── test_checkpoint_io.py           # 模拟写入中断与权重错配
│   ├── test_checkpoint.py              # 防止误用 smoke 权重或错误的最佳 checkpoint
│   ├── test_collect.py                 # 报告完整性、来源和指标单位
│   ├── test_features_storage.py        # 特征进度、PCA 和残差音频完整性
│   ├── test_features.py                # 六类特征的输出维度和数值检查
│   ├── test_handoff.py                 # B2 矩阵与检测器输入的对齐检查
│   ├── test_metrics.py                 # 验证同分处理、阈值和表 2、表 3 复算
│   ├── test_pipeline.py                # 验证采样顺序、跨 seed 汇总和特征恢复
│   ├── test_prepare_release.py         # 校验任务选择、解压范围、重复使用和冲突处理
│   ├── test_prepare.py                 # 检查 WAV 生成、续做及 PCM 指纹
│   ├── test_protocol.py                # 验证清单、标准化、路由和权重读写
│   ├── test_readout.py                 # 线性头统计量、CSAM 和类别权重
│   ├── test_recipe.py                  # 仅解析三条路径中的命令参数
│   ├── test_residual.py                # 验证音频转换、分离与 B2 数值一致性
│   ├── test_screen_replay.py           # 检查表 1 分数数组与 macro-F1
│   ├── test_screening.py               # 验证类别映射、特征摘要和固定探针
│   ├── test_small_splits.py            # 小样本抽取和数据校验
│   └── test_small_training.py          # 小模型身份、阈值与恢复状态
├── tools/
│   ├── evaluate_checkpoints.py         # 离线检查输入或按表评估现有权重
│   ├── export_models.py                # 转换主模型权重，导出清单及对齐的 B2
│   ├── pack_ablation.py                # 转换 MN-S 权重，导出各 seed 测试名单
│   ├── pack_baselines.py               # 导出四个对比系统的 12 份权重
│   ├── pack_runtime.py                 # 从原始实验索引导出名单与排除行号
│   ├── pack_scores.py                  # 对齐表 2、表 3 分数，去掉样本标识
│   ├── pack_screening_scores.py        # 打包表 1 分数和探针混淆矩阵
│   ├── pack_screening.py               # 打包表 1 线性权重、统计量和测试索引
│   ├── prepare_release.py              # 校验下载包，按任务解压并还原输入目录
│   └── verify_assets.py                # 校验全部或指定的外置文件
└── licenses/
    ├── aasist.txt                      # NAVER 的 AASIST 许可
    ├── apache.txt                      # 适用组件的 Apache 2.0 许可全文
    ├── fad.txt                         # FAD 的许可和版权声明
    └── ssl.txt                         # SSL 反欺骗实现的许可
```

## 测试、引用与许可

安装测试依赖后，以下命令只运行不涉及训练或拟合的测试。拟合、参数更新及优化器恢复类测试需要显式选择。请勿在只做输入验收时启用它们。

```sh
python -m pip install -e ".[model,audio,features,test]"
python -m pytest -m "not fitting"
```

Jiajun Xu、Menglu Li、Xiao-Ping Zhang，*What Survives the Codec Shift: Pooled No-Vocals Residuals for Speech Deepfake Detection*，2026。[论文](https://arxiv.org/abs/2609.33375) · [引用元数据](CITATION.cff)

作者自有代码采用 [MIT + NO CLAUDE 1.0](LICENSE)。该许可有特定使用方限制，属于源码可用许可。第三方代码、语料和模型适用各自条款，见 [NOTICE.md](NOTICE.md)。
