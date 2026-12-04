"""MTSNet Whitening 沿用空间滤波主干的 seed 42 训练配方。"""

from configs.mtsnet_spatial_config import (
    BATCH_SIZE, EPOCHS, LEARNING_RATE, OPTIMIZER, SCHEDULER, SEED, SETTINGS as SPATIAL_SETTINGS,
    SGD_MOMENTUM, WEIGHT_DECAY,
)

SETTINGS = {**SPATIAL_SETTINGS, "spatial_shrinkage": 0.1}
