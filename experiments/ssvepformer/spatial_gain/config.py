"""与完整 spatial 共用频率锚点，仅允许每个虚拟通道的标量增益改变。"""

from configs.ssvepformer_spatial_config import (
    BATCH_SIZE, EPOCHS, LEARNING_RATE, OPTIMIZER, SCHEDULER, SGD_MOMENTUM,
    SETTINGS as SPATIAL_SETTINGS, WEIGHT_DECAY,
)

SETTINGS = {**SPATIAL_SETTINGS, "gain_only": True}
