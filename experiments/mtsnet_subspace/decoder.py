"""MTSNet 子空间对照使用的谐波投影和能量评分。"""

import torch

from experiments.ssvepformer.subject_templates.response import reference_design, standardize_trial


def harmonic_basis(frequencies, phases, seconds, harmonics):
    design = reference_design(frequencies, phases, seconds, harmonics)
    return torch.linalg.qr(design.mT, mode="reduced").Q  # [刺激, 时间, 谐波坐标]


def block_indices(labels, blocks, classes):
    # 按实际标签查找，不假定数据文件中的试次已经排序。
    unique = torch.unique(blocks, sorted=True)
    if len(unique) != 6:
        raise ValueError("需要 Benchmark 六个重复块")
    cells = [torch.where((blocks == b) & (labels == k))[0] for b in unique for k in range(classes)]
    if any(cell.numel() != 1 for cell in cells):
        raise ValueError("每名被试的每个刺激在每块中须恰好出现一次")
    return torch.cat(cells).reshape(len(unique), classes)


def summarize_source(trials, indices, basis):
    trials = standardize_trial(trials)
    by_block = trials[indices]  # [重复块, 刺激, 电极, 时间]
    halves = torch.stack((by_block[::2].mean(0), by_block[1::2].mean(0)))
    harmonic_responses = halves @ basis
    scatter = (trials @ trials.mT).mean(0)
    return harmonic_responses, scatter


def fit_temporal_subspace(responses, basis, rank, mispair=False):
    # [源被试, 刺激, 电极, 谐波坐标]。交叉乘积在独立重复之间计算。
    first, second = responses.unbind(1)
    if mispair:
        second = second.roll(1, dims=0)
    cross = (first.mT @ second).mean(0)
    values, vectors = torch.linalg.eigh((cross + cross.mT) / 2)
    positive = values[..., -rank:] > 0
    return basis @ (vectors[..., -rank:] * positive.unsqueeze(-2))


def whiten_trial(trials, scatter, shrinkage):
    channels = trials.shape[-2]
    mean_power = scatter.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-12)
    ridge = torch.eye(channels, dtype=trials.dtype, device=trials.device) * mean_power[..., None, None]
    lower = torch.linalg.cholesky((1 - shrinkage) * scatter + shrinkage * ridge)
    return torch.linalg.solve_triangular(lower, trials, upper=False)


def subspace_score(whitened, basis):
    # 最大平方奇异值给出当前试次在候选时间子空间上的最佳空间投影能量。
    projections = torch.einsum("bct,ktd->bkcd", whitened, basis)
    return torch.linalg.eigvalsh(projections.mT @ projections)[..., -1]


def score_trials(trials, paired, mispaired, harmonics, source_scatter, shrinkage):
    trials = standardize_trial(trials)
    adaptive = whiten_trial(trials, trials @ trials.mT, shrinkage)
    fixed = whiten_trial(trials, source_scatter, shrinkage)
    return {
        "paired_adaptive": subspace_score(adaptive, paired),
        "paired_fixed": subspace_score(fixed, paired),
        "mispaired_adaptive": subspace_score(adaptive, mispaired),
        "harmonics_adaptive": subspace_score(adaptive, harmonics),
    }
