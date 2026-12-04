"""通过独立重复块估计各刺激的跨被试响应分布。"""

import math

import torch

from .response import band_spectrum, spectral_coordinates, standardize_trial, whitening_matrix


def repeated_responses(trials, labels, blocks, classes, mask):
    unique_blocks = torch.unique(blocks, sorted=True)
    if len(unique_blocks) != 6:
        raise ValueError("本实验使用 Benchmark 的 6 次独立重复")
    indices = torch.stack([torch.stack([torch.where((blocks == b) & (labels == k))[0]
                                        for k in range(classes)]) for b in unique_blocks])
    if indices.shape[-1] != 1:
        raise ValueError("每一块都须对每个刺激恰有一条试次")
    trials = standardize_trial(trials)[indices.squeeze(-1)]
    spectra = band_spectrum(trials, mask)
    halves = torch.stack([spectra[::2].mean(0), spectra[1::2].mean(0)])
    residual = (spectra - spectra.mean(0)).flatten(0, 1).permute(2, 1, 0)
    # 每名被试、每个刺激均消耗一个类均值自由度。
    covariance = (residual @ residual.mH) / ((len(unique_blocks) - 1) * classes)
    return halves, covariance


def variance_terms(directions_from, independent_repeat, query, mean, shift):
    """两个半组均为 [刺激, 被试, 特征]，各自已沿被试轴去均值。"""
    # 在最多 34×34 的源被试 Gram 矩阵上分解，恢复单位长度的特征方向。
    squared, vectors = torch.linalg.eigh(directions_from @ directions_from.mT)
    basis = (vectors.mT @ directions_from) / squared.clamp_min(1e-8).sqrt().unsqueeze(-1)
    valid = squared > squared[..., -1:] * 1e-6
    first = directions_from @ basis.mT
    second = independent_repeat @ basis.mT
    projected = torch.einsum("bd,knd->bkn", query, basis) - (mean[:, None, :] * basis).sum(-1)
    corrections = {}
    for name, repeat in (("paired", second), ("shuffled", second.roll(shift, dims=1))):
        variance = ((first * repeat).sum(1) / (first.shape[1] - 1)).clamp_min(0) * valid
        # 各方向相对单位噪声协方差的高斯对数似然增量。
        corrections[name] = 0.5 * ((projected.square() * (variance / (1 + variance))).sum(-1)
                                   - torch.log1p(variance).sum(-1))
    return corrections


def variation_scores(query, responses, covariance, mask, shrinkage):
    # 在正频率上，实部和虚部各对应复方差的一半。用单位噪声近似计算似然。
    whiten = whitening_matrix(covariance.mean(0), shrinkage) * math.sqrt(2)
    query = spectral_coordinates(band_spectrum(standardize_trial(query), mask), whiten)
    halves = spectral_coordinates(responses, whiten).permute(1, 2, 0, 3)
    mean = halves.mean(dim=(0, 2))
    first, second = (halves - halves.mean(2, keepdim=True)).unbind(0)
    fixed = query @ mean.T - mean.square().sum(-1) / 2
    forward = variance_terms(first, second, query, mean, shift=1)
    reverse = variance_terms(second, first, query, mean, shift=-1)
    # 两半轮流确定主轴，再平均两个方向的对数似然。
    return {"mean": fixed, **{name: fixed + (value + reverse[name]) / 2 for name, value in forward.items()}}
