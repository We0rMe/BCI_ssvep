"""共享标准化 MTSNet 的训练配方，按 objective 选择源被试监督。"""

from configs.mtsnet_config import (
    BATCH_SIZE, EPOCHS, LEARNING_RATE, OPTIMIZER, SCHEDULER, SETTINGS as MTSNET_SETTINGS,
    SGD_MOMENTUM, WEIGHT_DECAY,
)


SETTINGS = {
    **MTSNET_SETTINGS,
    "objective": "prototype",  # ce / adversarial / prototype
    "prototype_weight": 0.1,
    "temperature": 0.1,
    "adversarial_weight": 0.1,  # 仅缩放传回编码器的反向身份梯度
    "shuffle_prototype_groups": False,  # 类内打乱被试分组的消融
}
