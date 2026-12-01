"""在 SSVEPformer 的通道组合层中学习随频率变化的空间滤波器。"""

import torch
from torch import nn

from models.ssvepformer import build_model as build_baseline, prepare_inputs


class FrequencySpatialFilter(nn.Module):
    def __init__(self, baseline, bins, anchors):
        super().__init__()
        if type(anchors) is not int or not 2 <= anchors <= bins:
            raise ValueError("空间滤波器的锚点数须在 2 与有效频点数之间")
        self.baseline = baseline
        # 第一个锚点使用全频共享权重。其余锚点在同一权重上学习偏移。
        self.offset = nn.Parameter(baseline.weight.new_zeros(baseline.out_channels, baseline.in_channels, anchors - 1))
        position = torch.linspace(0, anchors - 1, bins)
        distance = (position[None, :] - torch.arange(1, anchors)[:, None]).abs()
        self.register_buffer("basis", (1 - distance).clamp_min(0))

    def forward(self, x):
        real, imag = x.chunk(2, dim=-1)
        offset = self.offset @ self.basis
        real = torch.einsum("bcf,ocf->bof", real, offset)
        imag = torch.einsum("bcf,ocf->bof", imag, offset)
        return self.baseline(x) + torch.cat((real, imag), dim=-1)


def build_model(shapes, num_classes, settings):
    features = shapes[0][-1]
    if settings["input_type"] != "complex" or features % 2:
        raise ValueError("频率相关空间滤波需要按实部、虚部排列的复频谱")
    model = build_baseline(shapes, num_classes, settings)
    model.channel_combination[0] = FrequencySpatialFilter(
        model.channel_combination[0], features // 2, settings["spatial_anchors"]
    )
    return model
