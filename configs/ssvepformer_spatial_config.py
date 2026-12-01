"""使用随频率平滑变化的电极组合，其余配置沿用普通 SSVEPformer。"""

from configs.ssvepformer_config import (
    BATCH_SIZE, EPOCHS, LEARNING_RATE, OPTIMIZER, SCHEDULER, SGD_MOMENTUM,
    SUBNETWORK_SETTINGS, WEIGHT_DECAY,
)

SETTINGS = {**SUBNETWORK_SETTINGS, "spatial_anchors": 8}  # 在所选频段均匀布置，含两端
