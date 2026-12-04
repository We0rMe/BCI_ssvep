"""将各候选频率在当前 EEG 窗中的谐波证据加到 SSVEPformer 分类分数。"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from models.ssvepformer import build_model as build_backbone, prepare_inputs


def window_settings(archive, count, settings, sampling):
    if sampling:
        raise ValueError("逐试次谐波实验需要固定窗，以确定参考相位的时间原点")
    if settings["input_type"] != "complex" or settings["evidence_mode"] not in ("amplitude", "phase"):
        raise ValueError("需要复频谱输入，evidence_mode 须为 amplitude 或 phase")
    f = np.asarray(archive["frequencies_hz"], dtype=np.float64)
    phi = np.asarray(archive["phases_rad"], dtype=np.float64)
    if f.ndim != 1 or f.shape != phi.shape or not np.isfinite(phi).all():
        raise ValueError("频率与初相位须按类别一一对应")
    harmonics = settings["harmonics"]
    if type(harmonics) is not int or harmonics < 1:
        raise ValueError("谐波数须为正整数")
    orders = np.arange(1, harmonics + 1)
    frequencies = f[:, None] * orders
    low, high = settings["spectrum_hz"]
    step = settings["fft_resolution"]
    positions = (frequencies - low) / step
    bins = np.rint(positions)
    count_bins = round((high - low) / step) + int(settings["include_upper_bin"])
    if (not np.allclose(positions, bins, atol=1e-6, rtol=0)
            or not np.all((bins >= 0) & (bins < count_bins))):
        raise ValueError("候选频率及其谐波必须落在 EEG 输入的有效 FFT 频点上")
    start = archive["window_start_sample"].item() / archive["sampling_rate_hz"].item()
    offset = 2 * np.pi * frequencies * (start - settings["stimulus_onset_seconds"]) + phi[:, None] * orders
    return {**settings, "harmonic_bins": bins.astype(np.int64), "reference_angles": offset.astype(np.float32)}


class HarmonicEvidence(nn.Module):
    def __init__(self, shapes, num_classes, settings):
        super().__init__()
        self.backbone = build_backbone(shapes, num_classes, settings)
        bins = torch.from_numpy(settings["harmonic_bins"])
        harmonics = settings["harmonics"]
        if bins.shape != (num_classes, harmonics):
            raise ValueError("刺激表与输出类别数不符")
        self.register_buffer("bins", bins)
        self.mode = settings["evidence_mode"]
        features = shapes[0][0] * harmonics
        hidden = settings["evidence_hidden"]
        self.amplitude_projection = nn.Linear(features, hidden)
        self.readout = nn.Linear(hidden, 1, bias=False)
        nn.init.zeros_(self.readout.weight)  # 首次前向精确等于普通 SSVEPformer
        if self.mode == "phase":
            self.register_buffer("reference_angles", torch.from_numpy(settings["reference_angles"]))
            self.phase_shift = nn.Parameter(torch.zeros(harmonics))
            self.phase_projection = nn.Linear(2 * features, hidden, bias=False)

    def candidate_features(self, eeg):
        # 已有 FFT 的实、虚部是同一 EEG 窗在这些频率上的复数投影。
        real, imag = eeg.chunk(2, dim=-1)
        real = real[:, :, self.bins].transpose(1, 2)  # [batch, candidate, electrode, harmonic]
        imag = imag[:, :, self.bins].transpose(1, 2)
        power = real.square() + imag.square()
        # 每个试次只用一个尺度，保留候选、通道和谐波之间的相对强度。
        scale = power.mean(dim=(1, 2, 3), keepdim=True).sqrt().clamp_min(1e-12)
        amplitude = (power.sqrt() / scale).flatten(2)
        if self.mode == "amplitude":
            return amplitude, None
        angle = (self.reference_angles + self.phase_shift)[:, None, :]
        cos, sin = angle.cos(), angle.sin()
        aligned_real = (real * cos + imag * sin) / scale
        aligned_imag = (imag * cos - real * sin) / scale
        return amplitude, torch.cat((aligned_real.flatten(2), aligned_imag.flatten(2)), dim=-1)

    def forward(self, eeg):
        logits = self.backbone(eeg)
        amplitude, phase = self.candidate_features(eeg)
        hidden = self.amplitude_projection(amplitude)
        if phase is not None:
            hidden = hidden + self.phase_projection(phase)
        return logits + self.readout(F.gelu(hidden)).squeeze(-1)


def build_model(shapes, num_classes, settings):
    return HarmonicEvidence(shapes, num_classes, settings)
