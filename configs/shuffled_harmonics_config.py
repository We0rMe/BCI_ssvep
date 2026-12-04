"""保持基频和刺激编码，分别打乱第 2 至 4 阶的候选对应关系。"""

from configs.spatial_harmonics_config import (
    BATCH_SIZE, EPOCHS, LEARNING_RATE, OPTIMIZER, SCHEDULER, SGD_MOMENTUM,
    SETTINGS as ALIGNED_SETTINGS, WEIGHT_DECAY,
)

SETTINGS = {**ALIGNED_SETTINGS, "harmonic_layout": "shuffled"}
