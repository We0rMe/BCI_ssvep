"""只用源被试监督训练 MTSNet，推断沿用普通 40 类分类头。"""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data_preprocess import config as data_config
from models.mtsnet import MTSNet, prepare_inputs


def window_settings(archive, count, settings, sampling):
    if sampling or int(archive.get("preprocess_id", 1)) != 1:
        raise ValueError("mtsnet_dg 使用预处理 1 的固定窗")
    return {**settings, "num_sources": len(archive["subject_ids"]) - 1}


def source_groups(settings, sources, labels, seed):
    """行与本折训练被试顺序一致，组编号为 0 至源被试数减一。"""
    if settings["objective"] == "ce":
        return None
    if len(sources) < 2:
        raise ValueError("域泛化训练至少需要两名源被试")
    groups = np.repeat(np.arange(len(sources), dtype=np.int64)[:, None], len(labels), axis=1)
    if settings["shuffle_prototype_groups"]:
        rng = np.random.default_rng(seed)
        for label in np.unique(labels):
            columns = labels == label
            cells = groups[:, columns]
            groups[:, columns] = rng.permutation(cells.ravel()).reshape(cells.shape)
    return groups


class ReverseGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, weight):
        ctx.weight = weight
        return value.view_as(value)

    @staticmethod
    def backward(ctx, gradient):
        return -ctx.weight * gradient, None


class MTSNetDG(MTSNet):
    def __init__(self, shapes, classes, settings):
        super().__init__(shapes, classes, settings)
        self.objective = settings["objective"]
        if self.objective not in ("ce", "adversarial", "prototype"):
            raise ValueError("objective 须选 ce、adversarial 或 prototype")
        if settings["shuffle_prototype_groups"] and self.objective != "prototype":
            raise ValueError("类内打乱分组仅适用于原型消融")
        self.num_sources = settings.get("num_sources", data_config.NUM_SUBJECTS - 1)
        self.num_classes = classes
        self.feature_dim = self.classifier[-1].in_features
        if self.objective == "adversarial":
            self.reversal_weight = settings["adversarial_weight"]
            if not math.isfinite(self.reversal_weight) or self.reversal_weight < 0:
                raise ValueError("身份梯度权重须为非负有限数")
            self.subject_head = nn.Linear(self.feature_dim, self.num_sources)
        if self.objective == "prototype":
            self.temperature = settings["temperature"]
            if not math.isfinite(self.temperature) or self.temperature <= 0:
                raise ValueError("原型温度须为正有限数")
            if not math.isfinite(settings["prototype_weight"]) or settings["prototype_weight"] < 0:
                raise ValueError("原型权重须为非负有限数")
            # 由每轮开始时的模型和训练集重建，推断及 checkpoint 均不依赖它。
            self.register_buffer("prototypes", None, persistent=False)

    def forward(self, eeg, spectrum, groups=None):
        if groups is None:
            return super().forward(eeg, spectrum)
        features = self.encode_features(eeg, spectrum)
        logits = self.classifier[-1](self.classifier[-2](features))
        if self.objective == "adversarial":
            reversed_features = ReverseGradient.apply(features, self.reversal_weight)
            return {"logits": logits, "subject_logits": self.subject_head(reversed_features), "groups": groups}
        if self.prototypes is None:
            raise RuntimeError("原型表尚未构造，请在本轮第一个 batch 前调用 prepare_epoch。")
        candidates = self.prototypes[groups]
        scores = torch.bmm(candidates, F.normalize(features, dim=1).unsqueeze(-1)).squeeze(-1)
        return {"logits": logits, "prototype_logits": scores / self.temperature}


def build_model(shapes, num_classes, settings):
    return MTSNetDG(shapes, num_classes, settings)


def joint_loss(output, labels, settings):
    objective = settings["objective"]
    if objective == "ce":
        return F.cross_entropy(output, labels)
    if not isinstance(output, dict):
        raise ValueError(
            f"mtsnet_dg 的 {objective} 目标只收到刺激分类 logits。"
            "请核对训练或预检是否使用 fixed_training_loader，并将源被试分组随 EEG 输入模型。"
        )
    classification = F.cross_entropy(output["logits"], labels)
    if objective == "adversarial":
        return classification + F.cross_entropy(output["subject_logits"], output["groups"])
    return classification + settings["prototype_weight"] * F.cross_entropy(output["prototype_logits"], labels)


@torch.no_grad()
def prepare_epoch(model, loader, device):
    if model.objective != "prototype":
        return
    # 直接顺序遍历训练 dataset，不消耗训练 batch 的 shuffle 或 dropout 随机数。
    dataset = loader.dataset
    shape = (model.num_sources * model.num_classes, model.feature_dim)
    sums = torch.zeros(shape, dtype=torch.float64)
    counts = torch.zeros(shape[0], dtype=torch.long)
    was_training = model.training
    model.eval()
    try:
        for start in range(0, len(dataset), loader.batch_size):
            eeg, spectrum, groups, labels = dataset[start:start + loader.batch_size]
            features = model.encode_features(eeg.to(device), spectrum.to(device))
            indices = groups * model.num_classes + labels
            sums.index_add_(0, indices, features.to(device="cpu", dtype=sums.dtype))
            counts += torch.bincount(indices, minlength=len(counts))
    finally:
        model.train(was_training)
    if torch.any(counts == 0):
        raise ValueError("完整 Benchmark 的每个源组须覆盖所有刺激类别")
    means = (sums / counts[:, None]).reshape(model.num_sources, model.num_classes, model.feature_dim)
    peers = (means.sum(dim=0, keepdim=True) - means) / (model.num_sources - 1)
    model.prototypes = F.normalize(peers, dim=-1).to(model.classifier[-1].weight)
