"""固定窗刺激模板匹配实验；EEG 端和训练配方沿用 SSVEPformer。"""

from configs.ssvepformer_config import (
    BATCH_SIZE, EPOCHS, LEARNING_RATE, OPTIMIZER, SCHEDULER, SGD_MOMENTUM,
    SUBNETWORK_SETTINGS, WEIGHT_DECAY,
)
from data_preprocess.config import CUE_SECONDS


SETTINGS = {
    **SUBNETWORK_SETTINGS,
    "template_mode": "C",  # A 可学习类别向量，B 零初相位谐波，C 真实初相位谐波
    "harmonics": 4,
    "template_hidden": 128,
    "initial_logit_scale": 10.0,
    "stimulus_onset_seconds": CUE_SECONDS,  # 相对整条 trial 的视觉刺激开始时间
}
