"""MTSNet 双方向空间滤波与完整空间版使用相同的训练配方。"""

from configs.mtsnet_spatial_config import (
    BATCH_SIZE, EPOCHS, LEARNING_RATE, OPTIMIZER, SCHEDULER, SEED, SETTINGS as SPATIAL_SETTINGS,
    SGD_MOMENTUM, WEIGHT_DECAY,
)


SETTINGS = {**SPATIAL_SETTINGS, "spatial_variant": "rank2"}
