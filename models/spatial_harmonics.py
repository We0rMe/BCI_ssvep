"""先按物理频率组合电极，再对候选刺激联合编码局部复频谱与全频上下文。"""

import numpy as np
import torch
from torch import nn

from models.ssvepformer import prepare_inputs
from models.ssvepformer_spatial import FrequencySpatialFilter


def window_settings(archive, count, settings, sampling):
    frequencies = np.asarray(archive["frequencies_hz"], dtype=np.float64)
    phases = np.asarray(archive["phases_rad"], dtype=np.float64)
    low, high = settings["spectrum_hz"]
    step = settings["fft_resolution"]
    orders = np.arange(1, settings["harmonics"] + 1)
    if (frequencies.ndim != 1 or len(frequencies) < 2 or phases.shape != frequencies.shape
            or not np.isfinite(phases).all() or len(np.unique(frequencies)) != len(frequencies)
            or not len(orders) or settings["input_type"] != "complex"):
        raise ValueError("需要复频谱、有效的谐波数以及按类别排列的刺激频率与相位")
    positions = (frequencies[:, None] * orders - low) / step
    bins = np.rint(positions)
    bin_count = round((high - low) / step) + int(settings["include_upper_bin"])
    if not np.allclose(positions, bins, rtol=0, atol=1e-4) or not np.all((bins >= 0) & (bins < bin_count)):
        raise ValueError("各刺激及其谐波必须落入所选 FFT 网格")
    bins = bins.astype(np.int64)
    if settings["harmonic_layout"] == "shuffled":
        # 对每阶使用独立随机单环置换：每个位置恰好使用一次，没有候选保留正确的高阶连接。
        rng = np.random.default_rng(settings["layout_seed"])
        for column in range(1, len(orders)):
            cycle = rng.permutation(len(frequencies))
            bins[cycle, column] = bins[np.roll(cycle, 1), column]
    elif settings["harmonic_layout"] != "aligned":
        raise ValueError("harmonic_layout 须为 aligned 或 shuffled")
    codes = np.column_stack(((frequencies - low) / (high - low), np.cos(phases), np.sin(phases)))
    return {**settings, "harmonic_bins": bins, "stimulus_codes": codes.astype(np.float32)}


class SpatialHarmonicEncoder(nn.Module):
    def __init__(self, shape, classes, settings):
        super().__init__()
        channels, features = shape
        bins = features // 2
        indices = torch.as_tensor(settings["harmonic_bins"])
        if (features % 2 or indices.shape != (classes, settings["harmonics"]) or
                indices.max() >= bins or not 1 <= settings["context_bands"] <= bins):
            raise ValueError("输入复频谱、类别或上下文频带个数与刺激表不符")
        self.register_buffer("indices", indices)
        self.register_buffer("codes", torch.as_tensor(settings["stimulus_codes"]))
        spatial_channels = channels * settings["spatial_multiplier"]
        conv = nn.Conv1d(channels, spatial_channels, 1)
        nn.init.normal_(conv.weight, std=settings["init_std"])
        nn.init.zeros_(conv.bias)
        self.spatial = nn.Sequential(
            FrequencySpatialFilter(conv, bins, settings["spatial_anchors"]),
            nn.LayerNorm(features), nn.GELU(), nn.Dropout(settings["dropout"]),
        )
        width, kernel = settings["local_width"], settings["local_kernel"]
        if kernel < 1 or kernel % 2 == 0:
            raise ValueError("局部频谱卷积需要正奇数核宽")
        self.local = nn.Sequential(
            nn.Conv1d(2 * spatial_channels, width, kernel, padding=kernel // 2), nn.GELU(),
            nn.Conv1d(width, width, 5, padding=2), nn.GELU(),
        )
        self.bands = settings["context_bands"]
        self.context = nn.Linear(self.bands * width, width)
        self.readout = nn.Sequential(
            nn.Linear((settings["harmonics"] + 1) * width + self.codes.size(1), 2 * width),
            nn.LayerNorm(2 * width), nn.GELU(), nn.Dropout(settings["dropout"]), nn.Linear(2 * width, 1),
        )

    def forward(self, eeg):
        real, imag = self.spatial(eeg).chunk(2, dim=-1)
        local = self.local(torch.cat((real, imag), dim=1))
        # [试次, 类别, 谐波阶数, 局部特征]。所有候选共用同一编码器。
        harmonics = local[:, :, self.indices].permute(0, 2, 3, 1).flatten(2)
        bands = torch.cat([band.mean(-1) for band in local.tensor_split(self.bands, dim=-1)], dim=-1)
        context = self.context(bands)[:, None, :].expand(-1, len(self.codes), -1)
        codes = self.codes.expand(len(eeg), -1, -1)
        return self.readout(torch.cat((harmonics, context, codes), dim=-1)).squeeze(-1)


def build_model(shapes, num_classes, settings):
    return SpatialHarmonicEncoder(shapes[0], num_classes, settings)
