# SSVEP 模型复现与比较

本项目使用同一份 Benchmark 裁窗数据和同一套 LOSO 协议，比较 iFuzzyTL、SSVEPformer、SSVEPformer eKAN、FB-SSVEPformer、SpikeTFNet、EEG-Deformer、MTSNet 和 SsvepGPT 等模型。 [SSVEPformer 与 FB-SSVEPformer](https://arxiv.org/abs/2210.04172) · [EEG-Deformer](https://github.com/yi-ding-cs/EEG-Deformer) · [MTSNet 作者实现](https://github.com/lanzhen19/MTSNet/blob/main/MTSNet.py)

## SSVEPformer 系列

完整模型的网络与训练配方分别放在 `models/` 和 `configs/`。普通版、FB、eKAN、Spatial 沿用原标识。新模型 `spatial_harmonics` 在 Spatial 的电极组合之后，成对编码实部与虚部的局部谱形，再联合各候选刺激的前四阶谐波邻域和全频上下文。测试时仅需当前 EEG 窗，刺激表对所有试次相同。

`shuffled_harmonics` 是同一网络的对照配置。它保留基频、每阶使用的频点集合以及候选的频率和初相位信息，只改变第 2 至 4 阶频点与候选的对应关系。两个配置分别从头训练。在共用配置为固定窗、预处理 1、种子 42、35 折时，从项目根目录执行：

```powershell
python -m smoke_test.check_gpu --models spatial_harmonics shuffled_harmonics
python train.py --models spatial_harmonics shuffled_harmonics --run-dir results/spatial_harmonics
python evaluate.py --run-dir results/spatial_harmonics
```

小实验集中在 `experiments/ssvepformer/`。下表的模块均可通过 `python -m experiments.ssvepformer.<子目录> --help` 查看入口。历史运行清单继续使用原模型标识。

| 子目录 | 用途 | 历史模型或实验名 |
| --- | --- | --- |
| `template_head` | A/B/C 类别向量与刺激模板分类头 | `ssvep_match` |
| `harmonic_residual` | 用谐波幅值或相位修正分类分数 | `ssvep_harmonic` |
| `spatial_gain` | 对照频率增益和完整电极组合，共用正式 Spatial 滤波层 | `ssvepformer_gain`、`ssvepformer_spatial_controls` |
| `subject_templates` | 源被试实测模板、个体差异与冻结 Spatial 的融合 | `ssvep_response_bank` 等 |

## 准备数据与运行

从项目根目录执行以下命令。服务器环境使用 Python 3.12 和 `requirements.txt` 中的 CUDA 12.8 依赖。

```text
python -m pip install -r requirements.txt
python -m data_preprocess.preprocess
python -m smoke_test.check_gpu
```

核对下文的 GPU 预热报告后，再开始正式训练与评估。

```text
python train.py
python evaluate.py
```

原始数据默认位于 `data/benchmark/`，需要 `S1.mat` 至 `S35.mat`、`64-channels.loc` 和 `Freq_Phase.mat`。在 `data_preprocess/config.py` 修改原始数据路径和 `WINDOW_SECONDS`。运行 `python -m data_preprocess.preprocess` 可生成下表中的两个文件。

在 `configs/config.py` 中设置 `PREPROCESS_IDS`，训练和评估共用这项选择。默认 `(1,)` 使用原流程，`(2,)` 使用整试次滤波，`(1, 2)` 依次独立运行两次。表中的实验根目录由 `RESULT_NAME` 或 `--run-dir` 指定。

| 编号 | 预处理顺序 | 数据文件（位于 data_preprocess） | 训练、断点与评估目录 |
|---|---|---|---|
| 1 | 先截取分类窗，再在窗内滤波 | `benchmark.npz` | 实验根目录 |
| 2 | 先在整条 6 秒试次上滤波，再截取分类窗 | `benchmark_full_trial.npz` | 实验根目录下的 `preprocess_2/` |

两种数据使用相同的九个通道、250 Hz 采样率、试次标签和 `[0.64, 0.64+d)` 分类窗。常规输入采用原型阶数为 4 的 8–64 Hz 巴特沃斯双向滤波。编号 2 的滤波会用到分类窗前后的同一试次数据。FB 在准备模型输入时对原始波形应用自己的 Chebyshev-I 子带滤波器，并遵循所选的滤波与截窗顺序。

| 模型 | 默认输入（省略批次轴） |
| --- | --- |
| `ssvepformer` | `[9, 562]`，复频谱实部与虚部沿频率轴拼接 |
| `ssvepformer_eKAN` | `[9, 562]`，使用 eKAN 分类头 |
| `awknet` | `[9, 125]` 或 `[9, 250]`，三级可学习时间小波、时空卷积和 KAN 分类头 |
| `ifuzzytl` | `[9, 125]` 或 `[9, 250]`，空间与时间模糊滤波、时间平均池化和 MLP 分类头 |
| `fb-ssvepformer` | `[3, 9, 562]`，三个子带各自做复频谱变换 |
| `spiketfnet` | `[9, 采样点]` 和 `[9, 560]`，时域与复频谱双输入 |
| `eeg-deformer` | `[9, 采样点]`，默认 3 个 HCT 块 |
| `mtsnet` | `[9, 采样点]` 和 `[9, 560]`，分别编码时域与复频谱，再沿特征轴拼接并融合 |
| `ssvepgpt` | `[9, 采样点]` 和 `[9, 562]`，用联合自注意力编码时域短片段和各电极的整窗复频谱 |
| `ssvepGPT_Linear` | `[9, 562]`，按电极顺序展开 RMS 归一化复频谱，用单个线性层输出 40 类 logits |

`ssvepGPT_Linear` 的模型和训练配方独立配置。每个试次用全部电极和采样点计算一个 RMS，再计算 8–64 Hz 整窗复频谱。Adam 的耦合 L2 系数为 `1e-5`，作用于权重和偏置。与现有 SsvepGPT RMS 结果对照时使用预处理 1、固定 100 轮和独立的结果目录。CPU 冒烟入口为 `python -m smoke_test.check_ssvepGPT_Linear`。

SsvepGPT 借鉴 SleepGPT 的分域前馈和统一时频注意力，使用 Benchmark 标签和共用交叉熵从头训练。每 25 点生成一个时域 token。每个电极在整窗上计算复频谱，保留 8–64 Hz（含两端）、0.2 Hz 网格及 `1 / 窗内采样点数` 缩放。默认将 281 个频点依次分成 71、70、70、70 点的四带，带内配对实部和虚部，各带共用线性投影并加上可学习的频带位置嵌入。九个电极共生成 36 个频域 token。两个域共享电极嵌入，时域另加片段位置嵌入。模型宽度 48、4 个头、3 层，每层均允许跨域注意，前两层分域前馈，最后一层共享前馈。分域平均池化后拼接做 40 类分类。模型配置中的 `spectrum_bands = 1` 可复用整谱投影，评估旧实验时按其运行清单构建模型。[SleepGPT 官方实现](https://github.com/LordXX505/SleepGPT)

MTSNet 从同一滤波试次取得两路输入。频域分支将波形补零至 1250 点，在 8.0 至 63.8 Hz 每隔 0.2 Hz 取一个频点，乘以 `2 / 窗内采样点数` 后沿末轴拼接实部和虚部。该变换逐试次独立计算。模型默认使用两个时域块（核长 15、31 串联）、两个频域块（核长 31）和两个融合块（核长 31、15、7 并联）。频谱和模型参数见 `configs/mtsnet_config.py`。各折从头训练，使用共用交叉熵。

EEG-Deformer 的输入在 `configs/eeg-deformer_config.py` 中选择。`INPUT_TYPE = "time"` 保留时域基线。
设为 `"complex_channels"` 后，对每个已滤波的试次独立做实数 FFT，按原窗采样点数归一化，在 8–64 Hz 每隔 0.2 Hz 取一个频点（含两端）。九通道实部在前、九通道虚部在后，输入形状为 `[18, 281]`。设为 `"complex"` 时，每个通道沿最后一轴拼接实部和虚部，形状为 `[9, 562]`。切换表示时用 `--run-dir` 指定新的结果目录，可以直接复用已有预处理文件。评估按该次实验保存的输入设置加载模型，ITR 仍按实际裁窗时长计算。

## 训练设置

每折留出一名被试用于测试，其余 34 名被试的全部试次参与训练。默认运行 35 折；将共用配置中的 `LOSO_FOLDS` 设为 N，只运行依次留出 S1 至 SN 的前 N 折，每折仍用其余 34 人训练。每折从头训练到配置的轮数，测试使用末轮权重。测试 ACC 和 ITR 由 `evaluate.py` 单独计算。

普通 SSVEPformer 使用固定学习率 0.001、SGD 动量 0.9、L2 系数 0.001、batch 128 和 100 轮训练。L2 惩罚由 SGD 的 `weight_decay` 实现。重训时请使用新的实验目录，以保留采用原训练配方的结果。

普通 SSVEPformer、FB 的各个子网及 eKAN 共用 `configs/ssvepformer_config.py` 中的主干配置。对默认复频谱输入，通道组合层和编码器在每个空间通道内，沿实部与虚部拼接而成的 562 维特征轴做 LayerNorm。分类头沿 240 个隐藏特征做 LayerNorm。卷积和线性层权重采用均值 0、标准差 0.01 的正态初始化，沿用编号 1 上验证过的基线。该标准差对应方差 0.0001，与作者公开稿写出的方差 0.01 有别。FB 的融合卷积和 eKAN 输出层的基础线性权重、样条系数也使用基线标准差。评估历史运行时按其清单选择归一化轴。[原文第 2.4、2.6 节](https://arxiv.org/pdf/2210.04172)

模型选择（`MODELS`）、设备、随机种子、LOSO 折数、确定性与 TF32 开关、ITR 附加时长和 GPU 预热与计时批数都在 `configs/config.py` 中设置。

每个模型的结构和训练超参数在 `configs/<模型名>_config.py`。可分别调整 batch、优化器（Adam、AdamW 或 SGD）、动量、权重衰减、学习率、调度器（固定学习率、余弦退火或线性预热后余弦衰减）和训练轮数。FB 复用 SSVEPformer 的子网结构参数，在自己的配置文件中设置训练参数、各子网预训练轮数和联合训练轮数。联合训练从各子网末轮权重开始。SpikeTFNet 的辅助损失权重在其自身配置文件设置。

直接运行 `python train.py` 会训练 `MODELS` 中的模型。`--models` 可以为单次运行覆盖该列表。以下命令将两个模型的结果保存在同一实验目录，每个模型按自己的配置训练。评估读取该目录中实验清单所列的模型、训练配方、输入设置和被试划分。

```text
python train.py --models mtsnet eeg-deformer --run-dir results/comparison
python evaluate.py --run-dir results/comparison
```

配置 `DEVICE = "cpu"` 使用 CPU，`DEVICE = "cuda"` 时通过 `CUDA_DEVICE_IDS` 选择一张或两张显卡。例如 `CUDA_DEVICE_IDS = (0, 1)` 时，第 1、3 个模型在卡 0 上依次训练，第 2、4 个模型在卡 1 上依次训练，两张卡各用一个进程并行工作。只选一个模型时使用第一张卡。GPU 预热使用相同的模型选择与设备分配规则。

### 固定前置窗与随机窗

在 `configs/config.py` 设置 `WINDOW_MODE`。默认 `"fixed"` 从整条 trial 的 0.64 s 开始取窗；`"random"` 在完整刺激段内抽取指定长度的连续窗，训练、GPU 预检和评估共用这一选择。

iFuzzyTL 预印本补充材料 I-A 写明 Benchmark 每条 trial 的有效刺激段是 0.50–5.50 s，I-C 写明训练每轮随机抽取 12,000 个窗，测试也随机取窗。作者没有给出随机起点的精确分布、是否跳过前 140 ms 或每条测试 trial 的抽窗数。项目将 `RANDOM_START_SECONDS` 默认设为 0.50，以整条 trial 为时间原点，在合法的整数采样点上均匀抽取起点。500 ms 窗的起点为第 125–1250 点，1 s 窗为第 125–1125 点，均包含两端，窗的右端最多到第 1375 点（不含）。要沿用视觉延迟假设，可把该配置改为 0.64，并换用新的实验目录。[数据段说明](https://arxiv.org/pdf/2410.12267v1#page=15) · [随机窗训练说明](https://arxiv.org/pdf/2410.12267v1#page=16)

每个 LOSO 折先划分被试。每轮从训练被试和各自的 trial 中均匀、有放回地抽取 `RANDOM_WINDOWS_PER_EPOCH` 个样本，每次独立选起点。相同种子、折、窗长和轮次可重建同一批窗，断点恢复后继续按轮次抽样。评估时每名留出被试的 240 条 trial 各抽一个窗，保持原标签和区块顺序；同种子下各模型使用相同的测试窗。各窗长的起点保存在 `predictions.npz` 的 `window_start_samples_125`、`window_start_samples_250` 中，与被试、trial 和 logits 对齐。随机窗 ACC 衡量刺激段内随机位置的识别能力；报告中的 ITR 仍按窗长加 0.5 s 计算，不能解释为刺激开始后立即输出的速率。

随机模式从 `data_preprocess/benchmark_full_trial.npz` 的原始整试次取数，服务器缺少该文件时运行 `python -m data_preprocess.preprocess`。预处理 1 在抽窗后滤波，预处理 2 在整试次上滤波后抽窗；FB 使用自身的子带滤波器。首次验证建议使用预处理 1，使滤波顺序与已有固定窗实验一致。随机模式的训练和评估结果位于实验目录下的 `random_windows/`，预检报告为 `smoke_test/output/random_windows/gpu_report.json`（预处理 2 再进入 `preprocess_2/`）。评估读取训练清单中的采样边界和种子。CPU 验证入口为 `python -m smoke_test.check_random_windows`。

### iFuzzyTL 固定前置窗实验

当前随机窗对照只运行 S1 留出折，训练使用 S2–S35，分别测试 500 ms 和 1 s。相对上一轮，空间层和时间层的 `log_width_weight_decay` 设为 0，其余参数沿用 AdamW 权重衰减 0.05。随机窗下界为 0.64 s，每轮 12,000 窗，batch 为 64，峰值学习率 5e-4，线性预热 20 轮，共 800 轮。结果目录是 `results/ifuzzytl_random_width_wd0_s01/random_windows/`。500 ms 的逐轮日志位于该目录下的 `ifuzzytl/125pt_s01/artifacts/training.log`。

默认实验使用预处理 1，从每个 trial 第 160 点（从零计数）起取 125 或 250 点，在窗内完成 8–64 Hz 滤波。模型直接读取 `eeg_125` 和 `eeg_250`。每折从头学习规则中心、宽度、投影和分类头，仅使用 34 名训练被试的 8,160 条固定窗。留出被试的 240 条固定窗用于末轮评估。论文在训练与测试时都随机取窗，其 Benchmark 的 62.22%（500 ms）和 85.81%（1 s）仅供跨协议参考。项目内比较使用同一预处理的逐被试 ACC 和 ITR。[IEEE 正式版](https://doi.org/10.1109/TSMC.2025.3614244) · [预印本补充材料 I-C](https://arxiv.org/pdf/2410.12267v1)

模型按 IEEE 图 2 和式（10）、（13）、（15）独立实现。空间层将每个电极的整窗波形投影后，与形状为 `[规则数, 采样点]` 的中心比较。时间层接收转置后的结果，对每个时间点与 `[规则数, 电极数]` 的中心比较。每条规则都有独立的查询和值投影，负的高斯距离沿规则轴做 softmax，再加权求和。时间平均池化后使用两层 MLP，隐藏宽度为 9，ReLU、dropout 0.3，输出 40 类 logits。两层各用 10 条规则。

`configs/ifuzzytl_config.py` 使用论文的 AdamW（β 为 0.9、0.95，ε 为 1e-8，权重衰减为 0.05），将论文的轮数上限 800 设为固定末轮。batch 64、峰值学习率 5e-4 和 20 轮线性预热是本实现的选择，首轮从峰值的 1/20 起步，之后按余弦衰减。每轮遍历一次训练被试的固定窗。中心以标准差为特征维数平方根倒数的正态分布初始化，宽度用对数参数保持为正。空间层与时间层的初始宽度分别取特征维数四次方根的 2 倍和 1 倍，以减轻初始高斯权重过度集中。这些初始化不依赖被试统计量。

本地 CPU 冒烟使用 `python -m smoke_test.check_ifuzzytl`，报告位于 `smoke_test/output/ifuzzytl/cpu.txt`。服务器准备好共用 NPZ 后，在项目根目录运行：

```text
python -m smoke_test.check_gpu --models ifuzzytl
```

GPU 预检在首折训练被试的真实数据上，每个窗长做 3 个预热 batch、5 个计时 batch 和 1 个算子采样 batch，包含前向、反向及 AdamW 更新。正式 LOSO 前，将 `smoke_test/output/gpu_report.json` 发回核对：

- 在 `models.ifuzzytl.windows` 核对输入为 `[64, 9, 125]` 和 `[64, 9, 250]`，输出在指定 GPU 上，均为 FP32 的 `[64, 40]`，`loss_and_gradients_finite` 为真。
- 在 `runtime` 核对 4090 D 型号与编号、PyTorch/CUDA 版本、确定性开关、cuBLAS 工作区和矩阵乘法 FP32 精度（默认 `ieee`）。在各窗长记录中核对单批耗时中位数、峰值显存、`observed_operators`、`cuda_activity_enabled` 和 `cuda_kernel_examples`。模型主要使用线性投影与逐元素运算。CUDA 事件不可用时，报告只能验证算子级信息。

当前模型为 `ifuzzytl`，固定窗实验目录为 `results/ifuzzytl/`。核对预检后，服务器用 `python train.py` 训练，再用 `python evaluate.py` 汇总。双卡对照时按计划顺序选择两个模型，设置 `CUDA_DEVICE_IDS = (0, 1)`，预检和训练使用相同的模型顺序，并使用新的实验目录。各卡独立训练各自的模型。

### AWKNet 的训练和预检

AWKNet 直接读取共用的滤波波形。每折从 db4 初始化，用训练被试的分类误差联合更新小波、卷积和 KAN。损失另含低通核能量、直流增益及偶数位移正交约束。A3 和 D3 在同一尺度拼接，D2 独立卷积，两路均保留时间顺序，再拼接特征进行分类。所有电极共享一组小波，评估留出被试时使用该折末轮权重。[原论文](https://doi.org/10.1109/TCE.2025.3540970) · [作者的 MI 实现](https://github.com/Songyu-EEGsignals/AdaptiveWavelets/blob/c73583db8ca17ca32af1ca7bedade33660c50c23/TrainAWDModel3KAN.py)

`configs/awknet_config.py` 默认使用 batch 64、Adam 和 100 轮余弦退火。小波初始学习率为 `1e-4`，权重衰减为零。其余参数使用 `1e-3` 和 `1e-5` 权重衰减。日志记录主干学习率，断点保存两组优化器状态。设置 `use_d2=False` 可对照仅保留 A3、D3 的版本，切换时请使用新实验目录。

本地 CPU 冒烟命令为 `python -m smoke_test.check_awknet`，结果保存在 `smoke_test/output/awknet/cpu.txt`。服务器准备好共用 NPZ 后，先在项目根目录执行 GPU 预检。单独测 AWKNet 时使用以下命令。多模型实验请把预检的模型列表和顺序设为与正式训练一致，使每个模型在相同的卡上预热。

```text
python -m smoke_test.check_gpu --models awknet
```

预检在首折训练被试上对每个窗长执行 3 个预热 batch、5 个计时 batch 和 1 个算子采样 batch，包括联合损失、反向传播及优化器更新。将 `smoke_test/output/gpu_report.json` 发回核对后再启动正式训练。重点核对以下信息。

- 输入为 FP32 时域数据，两个窗长分别为 `[64, 9, 125]` 和 `[64, 9, 250]`，输出为目标卡上的 FP32 `[64, 40]`。`loss_and_gradients_finite` 应为真。
- 核对实际 GPU 型号和卡号，以及 PyTorch、CUDA、cuDNN 版本。默认开启确定性算法与 cuDNN 确定性，关闭 cuDNN benchmark 与 TF32。核对 cuBLAS workspace 和 FP32 精度设置。
- 比较两个窗长的 batch 耗时中位数与峰值显存。结合 `observed_operators`、`cuda_activity_enabled` 和 `cuda_kernel_examples` 确认卷积及矩阵乘法实际后端。

### SsvepGPT 正式训练前的核对

在本地运行 `python -m smoke_test.check_ssvepgpt`，使用 S1–S3 的真实试次核对两个窗长的复频谱、跨域交互、反向传播和评估。结果写入 `smoke_test/output/ssvepgpt.txt`。

服务器准备好共用 NPZ 后，以正式实验的模型组合、设备编号和 batch 运行 `python -m smoke_test.check_gpu`。只测 SsvepGPT 单卡时，运行 `python -m smoke_test.check_gpu --models ssvepgpt`，在共用配置中设置 `CUDA_DEVICE_IDS = (0,)`。每个窗长先跑 3 个预热 batch、再计时 5 个，最后用 1 个 batch 记录算子，均取自首折训练被试，包含反向传播和优化器更新。

正式训练前核对 `smoke_test/output/gpu_report.json` 中的 `models.ssvepgpt`。默认单卡 batch 为 64，时域输入应为 `[64, 9, 125]` 或 `[64, 9, 250]`，频域输入为 `[64, 9, 562]`，输出为 FP32 的 `[64, 40]`。查看两个窗长的 `loss_and_gradients_finite`、batch 耗时中位数及峰值显存。核对 GPU 型号、确定性开关、cuBLAS workspace、FP32 精度设置，再结合 `observed_operators` 中的注意力算子及 `cuda_kernel_examples` 确认该设备实际使用的后端。CUDA 事件不可用时只能核对算子级记录。

### MTSNet 正式训练前的 GPU 核对

在 `configs/config.py` 中选定 MTSNet 和设备，在 `configs/mtsnet_config.py` 中设置 batch。单卡使用 `CUDA_DEVICE_IDS = (0,)`。在目标 4090 D 上准备好共用 NPZ 后，先单独运行 `python -m smoke_test.check_gpu`。默认对每个窗长取首折训练被试的真实 batch，预热 3 次、计时 5 次，再单独采样一次算子。每次均执行前向、交叉熵、反向和优化器更新。

正式 LOSO 前，将 `smoke_test/output/gpu_report.json` 中的 `models.mtsnet` 发回核对。

- 默认 batch 为 64。单卡两路输入应为 `[64, 9, 125]` 或 `[64, 9, 250]`，以及 `[64, 9, 560]`。两个窗长的 logits 均应为该卡上的 `[64, 40]`，且 `loss_and_gradients_finite` 为真。
- 核对 `runtime` 中的 GPU 型号、设备编号、PyTorch、CUDA、cuDNN 版本。默认使用 FP32，矩阵乘法和 cuDNN 卷积精度均为 `ieee`，确定性算法和 cuDNN 确定性开启，cuDNN benchmark 关闭。
- 结合 `observed_operators` 和 `cuda_kernel_examples` 判断实际执行的卷积与矩阵算子。若 CUDA 事件不可用，报告只能提供算子级证据。按窗长比较训练 batch 耗时中位数与峰值显存，再决定是否开始正式训练。

## 结果与断点

在 `configs/config.py` 中设置 `RESULT_NAME`。训练默认写入 `results/<RESULT_NAME>/`，评估默认从同一目录读取。命令行 `--run-dir` 可临时覆盖该路径。实验根目录的 `report.md` 给出跨模型测试 ACC 与 ITR，每个模型目录保留训练汇总和详细产物。

```text
results/benchmark_loso34/
├── report.md
├── artifacts/run.json
└── <模型名>/
    ├── report.md
    ├── artifacts/
    │   ├── test_by_subject.csv
    │   └── predictions.npz
    └── 125pt_s01/
        ├── train.png
        └── artifacts/
            ├── training.log
            └── checkpoint.pt
```

每个 epoch 保存 Loss、ACC、学习率和训练耗时，并更新曲线。同名实验重复执行 `python train.py` 会从上一个已提交的 epoch 恢复，已完成的折会跳过。FB 的 checkpoint 还记录训练阶段。数据、设备或训练配置有变时，更换 `RESULT_NAME` 或通过 `--run-dir` 选择新目录。

`evaluate.py` 只评估已完成的折。新实验加载末轮权重，历史实验按原协议加载最佳验证权重。逐被试计算 ACC、ITR，再按模型和窗长汇总均值 ± 总体标准差。ITR 的选择时间取 `d + 0.5 s`，准确率低于或等于机会水平时记为 0。计划折数全完成后显示汇总值。

## MTSNet 白化与线性判别

| 名称 | 实现位置 | 用途 |
| --- | --- | --- |
| `mtsnet_whitening` | `models/mtsnet_whitening.py`、`configs/mtsnet_whitening_config.py` | 在时域和复频谱入口共用逐试次空间白化矩阵，训练时学习混合强度。 |
| `mtsnet_lda` | `models/mtsnet_lda.py`、`configs/mtsnet_lda_config.py` | 训练 MTSNet Spatial，并用同折源被试拟合收缩线性判别器。推断时将两路类别得分分别标准化，再等权融合。 |
| `mtsnet_dg` | `experiments/mtsnet_dg/` | 对比交叉熵、被试对抗、真实身份原型和打乱身份原型。历史模型编号和运行命令均可继续使用。 |
| `mtsnet_subspace` | `experiments/mtsnet_subspace/` | 用已存的 MTSNet Spatial 折外预测比较响应子空间及 LDA 白化开关，复用正式模型的 LDA 计算。 |

两个正式模型均使用种子 42。采用预处理 1、固定窗，在项目根目录使用通用入口。以 LDA 为例：

```powershell
python train.py --models mtsnet_lda --run-dir results/mtsnet_lda/seed42
python evaluate.py --models mtsnet_lda --run-dir results/mtsnet_lda/seed42
```

运行白化模型时将两条命令中的 `mtsnet_lda` 换成 `mtsnet_whitening`。复算已有对照使用 `python -m experiments.mtsnet_subspace` 或 `python -m experiments.mtsnet_subspace --signed`，分别写入 `results/mtsnet_subspace/seed42` 和 `results/mtsnet_lda/controls/seed42`。后者记录复用旧主干的对照分数，独立训练的权重保存在正式训练目录。

## MTSNet 跨窗蒸馏实验

从项目根目录运行。实验固定使用预处理 1。每折读取 `results/mtsnet_constant_std` 中同一留出被试对应的 1000 ms 教师，仅对本折训练被试生成软标签。学生使用独立裁窗、滤波和标准化的 500 ms 输入。训练设置取自 `configs/mtsnet_config.py`，蒸馏温度为 2，交叉熵和温度平方修正后的 KL 损失各占一半。

```text
python -m experiments.mtsnet_distill --preflight
python -m experiments.mtsnet_distill
```

先核对 `smoke_test/output/mtsnet_distill/gpu_report.json`，默认学生输入应为 `[64, 9, 125]` 和 `[64, 9, 560]`。第二条命令从断点续训，完成后自动评估学生，将 ACC、ITR 和相对基线的逐被试配对汇总写入 `results/mtsnet_distill/report.md`。可用 `--teacher-dir` 指定来源实验，`--run-dir` 指定新的结果目录，`--evaluate-only` 单独评估学生。部署时按实验清单构建普通 125 点 MTSNet，加载学生 checkpoint 的 `model` 权重。CPU 冒烟命令为 `python -m smoke_test.check_mtsnet_distill`。

## MTSNet 频率相关空间滤波

`mtsnet_spatial`、`mtsnet_gain` 和 `mtsnet_rank2` 各有同名的模型文件和配置文件，使用共用训练、GPU 预检与评估入口。三者只改变频域入口的电极组合，均使用 8 个频率锚点。完整空间版学习各锚点的电极组合，增益版仅调整原电极组合的强弱，双方向版还允许每个虚拟通道学习两套跨频率共享的电极组合。跨窗蒸馏作为训练策略单独保留在 `experiments/mtsnet_distill/`。

从项目根目录运行以下命令。使用预处理 1、固定窗 500 ms 和 1000 ms、种子 42、35 折 LOSO。先核对 `smoke_test/output/gpu_report.json` 的两个模型与两个窗长，再开始训练。

```text
python -m smoke_test.check_gpu --models mtsnet_gain mtsnet_rank2
python train.py --models mtsnet_gain mtsnet_rank2 --run-dir results/mtsnet_spatial/controls/seed42
python evaluate.py --run-dir results/mtsnet_spatial/controls/seed42
```

两组使用同一运行清单，检查点按模型、窗长和留出被试分别保存，汇总见本次运行目录的 `report.md`。重复训练命令可恢复断点。历史完整空间版仍可通过 `python evaluate.py --run-dir results/mtsnet_spatial/seed42` 评估。

## MTSNet 跨被试训练

`python -m experiments.mtsnet_dg` 默认用种子 42 依次训练并评估 `ce`、`adversarial`、`prototype` 和 `prototype_shuffled`。预处理 1 的两个固定窗长（500、1000 ms）沿用共用 LOSO 评估，运行清单与断点按组写入 `results/mtsnet_dg/seed42/<组名>/`。用 `--objectives prototype` 单跑一组，`--preflight` 运行所选组的 GPU 预检，报告位于 `smoke_test/output/mtsnet_dg/seed42/<组名>/preflight/`。`--evaluate-only` 重评已完成的折，`--run-dir` 可覆盖输出根目录。

四组共用标准化 MTSNet。对抗组预测折内源被试 ID，身份头正常优化，传回主干的身份梯度乘以 −0.1。原型组每轮先关闭 dropout，用本折训练数据构建“被试 × 刺激”特征均值，扣除当前被试后对其他被试等权平均。训练时用 40 类余弦匹配交叉熵作辅助损失，温度和损失权重初值均为 0.1。以上参数在 `experiments/mtsnet_dg/config.py` 中设置。`prototype_shuffled` 在每个刺激类别内固定打乱源被试分组，保持各组试次数。所有组在测试时只从当前窗计算刺激分类分数。

## 使用旧 EEG-Deformer 权重

需要复用旧运行时，在 `configs/eeg-deformer_config.py` 将 `LEGACY_EEG_RUN_DIR` 填为旧实验根目录，例如 `r"I:\jjh\SSVEP\EEG-Deformer\results\eeg_deformer_seed42"`。若旧预处理文件已移动，再填写 `LEGACY_EEG_DATA_FILE`。可以通过 `--models`只训练其他模型，使用 `evaluate.py` 读取旧运行的 `artifacts/run.json`、原始预处理 NPZ 和各折 `checkpoint.pt`，并将结果写入 `eeg-deformer-legacy/`。评估会核对数据指纹、训练口径和各折被试。存在口径差异的旧结果在根报告中单列。

## 接入新模型

新增 `models/<模型名>.py` 和 `configs/<模型名>_config.py`，参照 MTSNet 配置提供本模型的训练参数和结构参数字典 `SETTINGS`，将模型名加入共用配置的 `MODELS` 或通过 `--models` 传入。新模型提供两个函数。

- `prepare_inputs(archive, count, settings)` 返回一个或多个 NumPy 输入数组组成的元组。每个数组的前两轴是 `[被试, 试次]`。从 `eeg_{count}` 读取共同滤波波形，从 `raw_{count}` 读取原始裁窗。需要 FFT 或子带滤波时可调用 `data_preprocess/features.py`。
- `build_model(shapes, num_classes, settings)` 接收各输入数组去掉前两轴后的形状，返回一个 `nn.Module`。`forward` 接收对应数量的输入张量，返回分类 logits 或包含 `logits` 的字典。联合损失可通过 `joint_loss(output, labels, settings)` 提供。FB 的阶段配置可参考其 `training_plan(settings)`。

本地可用 CPU 版 PyTorch 运行 `python -m smoke_test.check_pipeline`。它抽取 S1–S3 的少量真实试次，检查五个模型、两个窗长、断点恢复和旧权重的读取，并核对 MTSNet 的复频谱与梯度。冒烟产物放在 `smoke_test/output/`。
