"""按源被试拟合刺激响应，比较群体平均模板与逐被试模板。仅使用固定窗内的 EEG。"""

import math

import torch
from torch.nn import functional as F


def standardize_trial(eeg):
    centered = eeg - eeg.mean(dim=-1, keepdim=True)
    return centered / centered.square().mean(dim=(-2, -1), keepdim=True).sqrt().clamp_min(1e-12)


def reference_design(frequencies, phases, seconds, harmonics):
    orders = torch.arange(1, harmonics + 1)
    angles = (2 * math.pi * frequencies[:, None] * seconds + phases[:, None])[:, None, :] * orders[:, None]
    ref = torch.cat((angles.cos(), angles.sin()), dim=1)
    return (ref - ref.mean(dim=-1, keepdim=True)).float()


def trial_moments(trials, labels, classes):
    eeg = standardize_trial(trials)
    means = torch.stack([eeg[labels == k].mean(0) for k in range(classes)])
    if not means.isfinite().all():
        raise ValueError("每个源被试都需要全部目标的有效训练试次")
    return means, eeg - means[labels]


def summarize_subject(trials, labels, inverse_design):
    """每名被试独立计算。外层仅选择本折训练被试的统计量。"""
    means, centered = trial_moments(trials, labels, len(inverse_design))
    residual = centered.transpose(0, 1).reshape(trials.size(1), -1)
    covariance = residual @ residual.T / residual.size(1)
    return means @ inverse_design, covariance


def class_standardize(scores):
    centered = scores - scores.mean(-1, keepdim=True)
    return centered / centered.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-8)


def response_scores(query, coefficients, covariance, design, neighbors, shrinkage, temperature):
    """query 只有 EEG。每条试次独立评分，候选次序与归档的刺激表相同。"""
    noise = covariance.mean(0)
    noise = (1 - shrinkage) * noise + shrinkage * noise.diag().mean() * torch.eye(len(noise))
    values, vectors = torch.linalg.eigh(noise)
    whiten = (vectors * values.clamp_min(1e-12).rsqrt()) @ vectors.T
    query = F.normalize((whiten @ standardize_trial(query)).flatten(1), dim=1)
    smooth = torch.einsum("kj,sjch->skch", neighbors, coefficients)
    results = {}
    for label, response in (("direct", coefficients), ("smooth", smooth)):
        templates = (whiten @ response) @ design
        pooled = F.normalize(templates.mean(0).flatten(1), dim=-1)
        individual = F.normalize(templates.flatten(2), dim=-1)
        similarities = (query @ individual.flatten(0, 1).T).reshape(len(query), *individual.shape[:2])
        results[f"{label}_pooled"] = query @ pooled.T
        results[f"{label}_bank"] = temperature * (
            torch.logsumexp(similarities / temperature, dim=1) - math.log(len(templates))
        )
    return results


def band_spectrum(waveform, mask):
    return torch.fft.rfft(waveform, norm="ortho")[..., mask]


def spectral_summary(trials, labels, classes, mask):
    means, residual = trial_moments(trials, labels, classes)
    # 每个频点的矩阵轴依次为电极、试次；逐人计算便于安全地复用训练统计量。
    spectra = band_spectrum(residual, mask).permute(2, 1, 0)
    return means, (spectra @ spectra.mH) / len(trials)


def whitening_matrix(covariance, shrinkage):
    scale = covariance.diagonal(dim1=-2, dim2=-1).real.mean(-1)
    identity = torch.eye(covariance.size(-1), dtype=covariance.dtype, device=covariance.device)
    regularized = (1 - shrinkage) * covariance + shrinkage * scale[..., None, None] * identity
    values, vectors = torch.linalg.eigh(regularized)
    return (vectors * values.clamp_min(1e-12).rsqrt().unsqueeze(-2)) @ vectors.mH


def spectral_coordinates(spectrum, matrix):
    components = torch.einsum("fij,...jf->...if", matrix, spectrum)
    return torch.view_as_real(components).flatten(-3)


def whiten_spectrum(spectrum, matrix):
    return F.normalize(spectral_coordinates(spectrum, matrix), dim=-1)


def spectral_scores(query, templates, covariance, design, inverse, mask, shrinkage, temperature):
    query_spectrum = band_spectrum(standardize_trial(query), mask)
    banks = {"harmonic": band_spectrum((templates @ inverse) @ design, mask),
             "waveform": band_spectrum(templates, mask)}
    noise = covariance.mean(0)
    results = {}
    for mode, matrix in (("shared", noise.mean(0, keepdim=True)), ("per_bin", noise)):
        whiten = whitening_matrix(matrix, shrinkage)
        trials = whiten_spectrum(query_spectrum, whiten)
        for name, bank in banks.items():
            sources = whiten_spectrum(bank, whiten)
            scores = (trials @ sources.flatten(0, 1).T).reshape(len(trials), *sources.shape[:2])
            results[f"{name}_{mode}"] = temperature * (
                torch.logsumexp(scores / temperature, dim=1) - math.log(len(sources))
            )
    return results


def waveform_controls(query, templates, covariance, mask, shrinkage, temperature):
    """同一带内实测模板，交叉比较频点标量/完整通道协方差与平均/逐人模板。"""
    query_spectrum = band_spectrum(standardize_trial(query), mask)
    templates = band_spectrum(templates, mask)
    noise = covariance.mean(0)
    level = noise.diagonal(dim1=-2, dim2=-1).real.mean(-1)
    scalar = level.clamp_min(1e-12).rsqrt()[:, None, None] * torch.eye(noise.size(-1), dtype=noise.dtype)
    results = {}
    for mode, whiten in (("power", scalar), ("covariance", whitening_matrix(noise, shrinkage))):
        trials = whiten_spectrum(query_spectrum, whiten)
        pooled = whiten_spectrum(templates.mean(0), whiten)
        sources = whiten_spectrum(templates, whiten)
        scores = (trials @ sources.flatten(0, 1).T).reshape(len(trials), *sources.shape[:2])
        results[f"{mode}_pooled"] = trials @ pooled.T
        results[f"{mode}_bank"] = temperature * (
            torch.logsumexp(scores / temperature, dim=1) - math.log(len(sources))
        )
    return results
