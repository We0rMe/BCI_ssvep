"""MTSNet Spatial 与源被试收缩线性判别分析（LDA）融合。"""

import torch
from torch import nn

from data_preprocess import config as data
from data_preprocess.features import transform_subjects
from models import mtsnet_spatial
from models.mtsnet_whitening import whitening_matrix


def class_standardize(scores):
    centered = scores - scores.mean(-1, keepdim=True)
    return centered / centered.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-8)


def fusion_scores(backbone, discriminant, weight):
    return (1 - weight) * class_standardize(backbone) + weight * class_standardize(discriminant)


def spectral_features(trials, bins, spatial_shrinkage, adaptive):
    centered = trials - trials.mean(dim=-1, keepdim=True)
    trials = centered / centered.square().mean(dim=(-2, -1), keepdim=True).sqrt().clamp_min(1e-12)
    if adaptive:
        scatter = (trials @ trials.mT) / trials.shape[-1]
        # 对称白化保留原电极坐标顺序，让不同试次可以共用一个线性读出。
        trials = whitening_matrix(scatter, spatial_shrinkage) @ trials
    spectrum = torch.fft.rfft(trials, norm="ortho")[..., bins]
    return torch.view_as_real(spectrum).flatten(1).double()


def fit_readout(centers, total, per_class, shrinkage):
    scatter = total - per_class * (centers.T @ centers)
    scatter /= len(centers) * (per_class - 1)
    ridge = scatter.diagonal().mean().clamp_min(1e-12) * shrinkage
    scatter *= 1 - shrinkage
    scatter.diagonal().add_(ridge)
    weights = torch.cholesky_solve(centers.T.contiguous(), torch.linalg.cholesky(scatter))
    bias = -0.5 * (centers.T * weights).sum(0)
    return weights, bias


def window_settings(archive, count, settings, sampling):
    if sampling or int(archive.get("preprocess_id", 1)) != 1:
        raise ValueError("MTSNet Spatial LDA 使用预处理 1 的固定窗")
    return dict(settings, sampling_rate_hz=archive["sampling_rate_hz"].item())


def frequency_mask(samples, settings, device=None):
    fs = settings.get("sampling_rate_hz", data.SAMPLING_RATE_HZ)
    frequencies = torch.fft.rfftfreq(samples, 1 / fs, device=device)
    low, high = settings["band_hz"]
    return (frequencies >= low) & (frequencies <= high)


def prepare_inputs(archive, count, settings):
    bins = frequency_mask(count, settings)
    def transform(trials):
        return spectral_features(torch.from_numpy(trials), bins, settings["shrinkage"], True).float().numpy()

    features = transform_subjects(archive[f"eeg_{count}"], transform)
    return *mtsnet_spatial.prepare_inputs(archive, count, settings), features


class MTSNetSpatialLDA(nn.Module):
    def __init__(self, shapes, classes, settings):
        super().__init__()
        self.backbone = mtsnet_spatial.build_model(shapes[:2], classes, settings)
        self.settings = settings
        self.register_buffer("weights", torch.zeros(shapes[2][0], classes, dtype=torch.float64))
        self.register_buffer("bias", torch.zeros(classes, dtype=torch.float64))
        self.register_buffer("fitted", torch.tensor(False))

    def forward(self, eeg, spectrum, features):
        logits = self.backbone(eeg, spectrum)
        if self.training:
            return logits  # 主干与原版在同一训练配方下独立拟合。
        if not self.fitted:
            raise RuntimeError("请先使用本折源被试拟合 LDA，或加载已训练权重")
        scores = (features.double() @ self.weights + self.bias).float()
        return fusion_scores(logits, scores, self.settings["fusion_weight"])


def build_model(shapes, num_classes, settings):
    return MTSNetSpatialLDA(shapes, num_classes, settings)


@torch.no_grad()
def prepare_epoch(model, loader, device):
    if model.fitted:
        return
    # 直接取固定窗训练集。避免消耗主干使用的 shuffle 和 dropout 随机数。
    features, labels = loader.dataset.tensors[-2:]
    counts = torch.bincount(labels, minlength=model.bias.numel())
    if counts.numel() != model.bias.numel() or counts.min() < 2 or counts.min() != counts.max():
        raise ValueError("本折 LDA 需要全部刺激等量的源试次，每类至少两条")
    x = features.double()
    centers = torch.stack([x[labels == k].mean(0) for k in range(len(counts))])
    weights, bias = fit_readout(centers, x.T @ x, int(counts[0]), model.settings["lda_shrinkage"])
    model.weights.copy_(weights)
    model.bias.copy_(bias)
    model.fitted.fill_(True)
