# 用训练被试的刺激响应分布辅助 SSVEP 解码

在 Benchmark 预处理 1 的固定窗上，每折仅用 34 名训练被试的 EEG 和标签估计响应模型。测试时独立处理一条九通道试次，对所有 40 个刺激评分。Spatial 使用原留一折的冻结权重。对每条试次，分别将两路得分在 40 个候选上标准化，再等权平均。每组同时输出响应模型单独分类、融合分类和 Spatial 单独分类的结果。

## 复算

在项目根目录运行，需有 `data_preprocess/benchmark.npz` 及 `results/ssvepformer_spatial` 的训练清单和各折权重。这四条命令均在 CPU 上运行，各自写入独立目录。

```powershell
python -m experiments.ssvepformer.subject_templates
python -m experiments.ssvepformer.subject_templates --spectral-noise
python -m experiments.ssvepformer.subject_templates --waveform-controls
python -m experiments.ssvepformer.subject_templates --subject-variation
```

| 实验 | 检验的问题 | 结果目录（位于 results 下） |
| --- | --- | --- |
| 默认 | 四谐波投影后，是否应跨相邻刺激平滑、跨训练被试平均？ | ssvep_response_bank/seed42 |
| spectral-noise | 对同一组 8–64 Hz 原生 FFT 频点，比较四谐波投影与实测波形，以及全频共享与逐频点电极协方差。 | ssvep_response_spectrum/seed42 |
| waveform-controls | 对带内实测波形，比较逐频点的单一噪声功率与完整电极协方差，并比较跨人平均与保留逐人模板。 | ssvep_response_controls/seed42 |
| subject-variation | 保持群体均值和噪声估计一致，比较只使用群体均值、同人配对、错开一人配对。 | ssvep_response_variation/seed42 |

## 重复块如何进入模型

1. 每条试次先逐电极减去时间均值，再除以整条试次的均方根。对每名训练被试、每个刺激，分别平均第 1、3、5 块和第 2、4、6 块的复频谱。使用六块相对该被试同类均值的残差估计逐频点噪声协方差。向各向同性矩阵收缩 10% 后，对源响应和测试波形使用相同的白化变换。
2. 在每个类别内，将第一半的 34 名人均响应再沿被试轴中心化，求出人际差异的主成分方向。将另一半投影到同一方向，用两半对应被试的投影乘积估计可重复的方差。负估计截为零。交换两个半组，再计算一次。
3. 每个刺激得到群体平均响应和一组允许个体偏离该均值的方向。以单位背景噪声近似计算高斯对数似然，保留每个方向的方差惩罚，并平均两个半组方向所得的分数。评分涵盖整段带内实测波形。白化后不同频点独立是模型近似。
4. 错配对照仅将第二半的训练被试顺序循环移一位，反向计算时使用相反位移。两半的各类波形、平均值、主轴、训练数据量和评分规则均相同。它检验的是同一个人在两组重复中的对应关系。这里只有一种确定的错配，不能据此做置换检验。

## 已完成的种子 42 实验

以下准确率单位为 %，均按 35 名留出被试取平均。

| 模型 | 500 ms | 1000 ms |
| --- | ---: | ---: |
| Spatial | 50.44 | 81.36 |
| Spatial + 逐人实测模板，逐频点完整协方差 | 50.94 | 81.75 |
| Spatial + 群体均值高斯模型 | 50.26 | 81.04 |
| Spatial + 重复块错开一人配对 | 50.56 | 81.18 |
| Spatial + 重复块同人配对 | 50.64 | 82.01 |

在 1000 ms，同人配对相对错配提高 0.83 个百分点，35 人中 21 人提高、5 人持平、9 人下降。500 ms 的差值为 0.08 个百分点。与原 Spatial 相比，同人配对模型在两个窗长的平均差分别是 +0.20 和 +0.65 个百分点。按被试对准确率差配对重采样 50,000 次，描述性 95% 百分位区间分别为 [−1.20, 1.56] 和 [−0.50, 1.88] 个百分点。各轮均使用同一批 Benchmark 被试，属于探索性比较。

多参考信号聚合的参考来自[说话人验证研究](https://eurasip.org/Proceedings/Eusipco/Eusipco2025/pdfs/0000026.pdf)。独立重复估计可重复方差的方法参考 [Stringer 等的视觉神经科学研究](https://www.nature.com/articles/s41586-019-1346-5)。本实验在每个刺激内沿训练被试估计方差，并将该估计用于新被试的单试次分类。
