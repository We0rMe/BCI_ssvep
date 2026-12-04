"""按当前试次估计空间白化矩阵，并在 MTSNet Spatial 的两个输入端学习其混合比例。"""

import torch
from torch import nn

from data_preprocess.features import transform_subjects
from models import mtsnet_spatial


def whitening_matrix(cov, shrinkage):
    power = cov.diagonal(dim1=-2, dim2=-1).mean(-1)
    identity = torch.eye(cov.size(-1), dtype=cov.dtype, device=cov.device)
    regularized = (1 - shrinkage) * cov + shrinkage * power[..., None, None] * identity
    values, vectors = torch.linalg.eigh(regularized)
    return (vectors * values.clamp_min(1e-12).rsqrt().unsqueeze(-2)) @ vectors.mT


def trial_whitener(eeg, shrinkage):
    centered = eeg - eeg.mean(dim=-1, keepdim=True)
    cov = (centered @ centered.mT) / eeg.size(-1)
    power = cov.diagonal(dim1=-2, dim2=-1).mean(-1, keepdim=True).unsqueeze(-1)
    # 保持整条试次的尺度。无通道变化的常量窗使用恒等矩阵。
    identity = torch.eye(eeg.size(-2), dtype=eeg.dtype, device=eeg.device)
    relative = torch.where(power > 0, cov / power.clamp_min(torch.finfo(eeg.dtype).tiny), identity)
    return whitening_matrix(relative, shrinkage)


def window_settings(archive, count, settings, sampling):
    if sampling or int(archive.get("preprocess_id", 1)) != 1:
        raise ValueError("本实验使用预处理 1 的固定窗")
    if not 0 < settings["spatial_shrinkage"] <= 1:
        raise ValueError("协方差收缩系数须在 (0, 1] 内")
    return settings


def prepare_inputs(archive, count, settings):
    eeg, spectrum = mtsnet_spatial.prepare_inputs(archive, count, settings)
    # 矩阵仅依赖当前试次，无须在每个 epoch 重新做特征分解。
    def matrices(subject):
        return trial_whitener(torch.from_numpy(subject), settings["spatial_shrinkage"]).numpy()

    return eeg, spectrum, transform_subjects(eeg, matrices)


class MTSNetWhitening(nn.Module):
    def __init__(self, shapes, classes, settings):
        super().__init__()
        self.backbone = mtsnet_spatial.build_model(shapes[:2], classes, settings)
        self.mix = nn.Parameter(torch.zeros(()))
        self.shrinkage = settings["spatial_shrinkage"]

    def forward(self, eeg, spectrum, matrix=None):
        if matrix is None:
            matrix = trial_whitener(eeg, self.shrinkage)
        # 同一实矩阵作用于时域、频域实部及虚部，保留原有相位关系。
        mix = self.mix.tanh()
        eeg = eeg + mix * (matrix @ eeg - eeg)
        spectrum = spectrum + mix * (matrix @ spectrum - spectrum)
        return self.backbone(eeg, spectrum)


def build_model(shapes, num_classes, settings):
    return MTSNetWhitening(shapes, num_classes, settings)
