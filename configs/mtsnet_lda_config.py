"""MTSNet LDA 沿用空间滤波主干的训练配方，判别器只用同折源试次拟合。"""

from configs.mtsnet_spatial_config import (
    BATCH_SIZE, EPOCHS, LEARNING_RATE, OPTIMIZER, SCHEDULER, SEED, SETTINGS as SPATIAL_SETTINGS,
    SGD_MOMENTUM, WEIGHT_DECAY,
)
from data_preprocess.config import BANDPASS_HZ

LDA_SETTINGS = {"shrinkage": 0.1, "lda_shrinkage": 0.1, "fusion_weight": 0.5, "band_hz": BANDPASS_HZ}
SETTINGS = {**SPATIAL_SETTINGS, **LDA_SETTINGS}
