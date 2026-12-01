"""用 SSVEPformer 的 EEG 表征与可学习类别向量或刺激谐波模板匹配。"""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data_preprocess.features import window_features
from models.ssvepformer import SSVEPformer, model_config, prepare_inputs


def window_settings(archive, count, settings, sampling):
    if sampling:
        raise ValueError("ssvep_match 首轮对照使用固定窗，请选择 WINDOW_MODE='fixed'")
    mode = settings["template_mode"]
    if mode not in ("A", "B", "C") or settings["input_type"] != "complex":
        raise ValueError("ssvep_match 需要 A、B 或 C 模式和 complex 输入")
    if mode == "A":
        return settings

    # 两个数组下标均是类别标签；Benchmark 的标签顺序与频率升序不同。
    frequencies = np.asarray(archive["frequencies_hz"], dtype=np.float64)
    phases = np.asarray(archive["phases_rad"], dtype=np.float64)
    if (frequencies.ndim != 1 or phases.shape != frequencies.shape or
            not np.isfinite(frequencies).all() or not np.isfinite(phases).all()):
        raise ValueError("频率和初相位须为按类别排列的有限数值向量")
    if mode == "B":
        phases = np.zeros_like(phases)
    fs = archive["sampling_rate_hz"].item()
    harmonics = settings["harmonics"]
    if type(harmonics) is not int or harmonics < 1 or np.any(frequencies <= 0) or np.any(frequencies * harmonics >= fs / 2):
        raise ValueError("谐波数须为正整数，所有参考频率须在 (0, Nyquist) 内")
    samples = archive["window_start_sample"].item() + np.arange(count)
    time = samples / fs - settings["stimulus_onset_seconds"]
    angle = 2 * np.pi * frequencies[:, None] * time + phases[:, None]
    orders = np.arange(1, harmonics + 1)
    waves = np.sin(angle[:, None, :] * orders[None, :, None])
    return {**settings, "reference_spectra": window_features(waves, fs, settings)}


class SSVEPMatch(nn.Module):
    def __init__(self, input_shape, num_classes, settings):
        super().__init__()
        cfg = model_config(input_shape, num_classes, settings)
        self.eeg = SSVEPformer(cfg)
        embedding = self.eeg.classifier[-1].in_features
        self.eeg.classifier[-1] = nn.Identity()
        self.mode = cfg.template_mode
        if self.mode == "A":
            self.prototypes = nn.Parameter(torch.empty(num_classes, embedding))
            nn.init.normal_(self.prototypes, std=cfg.init_std)
        else:
            spectra = torch.from_numpy(settings["reference_spectra"])
            if spectra.shape != (num_classes, cfg.harmonics, cfg.features):
                raise ValueError("刺激模板的类别数、谐波数或特征维度与 EEG 模型不匹配")
            self.register_buffer("reference_spectra", spectra)
            self.template_encoder = nn.Sequential(
                nn.Flatten(start_dim=1), nn.Linear(cfg.harmonics * cfg.features, cfg.template_hidden),
                nn.LayerNorm(cfg.template_hidden), nn.GELU(), nn.Linear(cfg.template_hidden, embedding),
            )
            for layer in self.template_encoder:
                if isinstance(layer, nn.Linear):
                    nn.init.normal_(layer.weight, std=cfg.init_std)
                    nn.init.zeros_(layer.bias)
        self.log_scale = nn.Parameter(torch.tensor(math.log(cfg.initial_logit_scale)))

    def forward(self, eeg):
        signal = F.normalize(self.eeg(eeg), dim=-1)
        candidates = self.prototypes if self.mode == "A" else self.template_encoder(self.reference_spectra)
        similarity = signal @ F.normalize(candidates, dim=-1).T
        return self.log_scale.clamp(max=math.log(100.0)).exp() * similarity


def build_model(shapes, num_classes, settings):
    return SSVEPMatch(shapes[0], num_classes, settings)
