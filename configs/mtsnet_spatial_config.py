"""空间滤波实验沿用 MTSNet 的交叉熵训练配方。"""

from configs.mtsnet_config import (
    BATCH_SIZE, EPOCHS, LEARNING_RATE, OPTIMIZER, SCHEDULER, SETTINGS as MTSNET_SETTINGS,
    SGD_MOMENTUM, WEIGHT_DECAY,
)


SEED = 42
SETTINGS = {**MTSNET_SETTINGS, "spatial_anchors": 8}
