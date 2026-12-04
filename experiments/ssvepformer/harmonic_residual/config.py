"""逐试次谐波证据实验。主干和训练超参数沿用普通 SSVEPformer。"""

from configs.ssvepformer_config import (
    BATCH_SIZE, EPOCHS, LEARNING_RATE, OPTIMIZER, SCHEDULER, SGD_MOMENTUM,
    SUBNETWORK_SETTINGS, WEIGHT_DECAY,
)
from data_preprocess.config import CUE_SECONDS


SETTINGS = {
    **SUBNETWORK_SETTINGS,
    "evidence_mode": "phase",  # amplitude 或 phase
    "harmonics": 4,  # 基频至四次谐波
    "evidence_hidden": 32,
    "stimulus_onset_seconds": CUE_SECONDS,
}
