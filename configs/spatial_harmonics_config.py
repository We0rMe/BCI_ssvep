"""Spatial 前端与跨谐波频谱编码器。训练配方沿用 Spatial。"""

from configs.ssvepformer_spatial_config import (
    BATCH_SIZE, EPOCHS, LEARNING_RATE, OPTIMIZER, SCHEDULER, SGD_MOMENTUM,
    SETTINGS as SPATIAL_SETTINGS, WEIGHT_DECAY,
)

SETTINGS = {**SPATIAL_SETTINGS, "harmonic_layout": "aligned", "harmonics": 4,
            "local_width": 32, "local_kernel": 11, "context_bands": 8, "layout_seed": 42}
