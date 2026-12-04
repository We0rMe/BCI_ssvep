"""频率增益加两个跨频率共享的电极方向。"""

import torch
from torch import nn
from torch.nn import functional as F

from models.mtsnet import prepare_inputs
from models.mtsnet_spatial import build_spatial
from models.ssvepformer_spatial import FrequencySpatialFilter


class TwoDirectionFilter(FrequencySpatialFilter):
    """每个虚拟通道保留标量增益，另学两个跨频率共享的电极方向。"""

    def __init__(self, baseline, bins, anchors):
        super().__init__(baseline, bins, anchors, gain_only=True)
        # 保持原主干和后续 dropout 的随机数序列，系数从零开始。
        with torch.random.fork_rng(devices=[]):
            vectors = torch.randn(baseline.out_channels, baseline.in_channels, 2, dtype=baseline.weight.dtype)
        self.vectors = nn.Parameter(vectors)
        self.coefficients = nn.Parameter(self.offset.new_zeros(baseline.out_channels, 2, anchors - 1))

    def frequency_offset(self):
        direction = F.normalize(self.baseline.weight, dim=1)
        projection = (direction * self.vectors).sum(dim=1, keepdim=True)
        transverse = F.normalize(self.vectors - direction * projection, dim=1)
        return super().frequency_offset() + (transverse @ self.coefficients) @ self.basis


def build_model(shapes, num_classes, settings):
    return build_spatial(shapes, num_classes, settings, TwoDirectionFilter)
