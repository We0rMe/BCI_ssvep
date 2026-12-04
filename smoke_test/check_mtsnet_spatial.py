"""用真实短窗检查初始化、空间权重更新及实验入口。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from configs import config, mtsnet_spatial_config as cfg
from data_preprocess import config as data
from evaluate import evaluate_experiment
from models import mtsnet, mtsnet_spatial
from smoke_test.check_pipeline import make_small_data
from train import input_shapes, model_config, model_module, train_experiment


def check(directory):
    source = directory / "benchmark.npz"
    make_small_data(source)
    with np.load(source) as archive:
        inputs = mtsnet_spatial.prepare_inputs(archive, 125, cfg.SETTINGS)
    shapes = input_shapes(inputs)
    assert shapes == ((9, 125), (9, 560))
    batch = [torch.from_numpy(x[0]) for x in inputs]
    torch.manual_seed(42)
    baseline = mtsnet.build_model(shapes, 40, cfg.SETTINGS).eval()
    names = ("mtsnet_spatial", "mtsnet_gain", "mtsnet_rank2")
    gain_cfg, rank2_cfg = model_config("mtsnet_gain"), model_config("mtsnet_rank2")
    run = directory / "run"
    with (patch.object(data, "NUM_SUBJECTS", 3),
          patch.multiple(config, DEVICE="cpu", SEED=43, LOSO_FOLDS=1, WINDOW_MODE="fixed"),
          patch.object(data, "WINDOW_SECONDS", (0.5, 1.0)),
          patch.object(cfg, "EPOCHS", 1),
          patch.object(gain_cfg, "EPOCHS", 1), patch.object(rank2_cfg, "EPOCHS", 1)):
        train_experiment(source, run, names, preprocess_id=1)
        evaluate_experiment(source, run, preprocess_id=1)
    for name, added in zip(names, (1134, 126, 702), strict=True):
        check_variant(run, shapes, batch, baseline, name, added)


def check_variant(run, shapes, batch, baseline, name, added):
    options = model_config(name).SETTINGS
    torch.manual_seed(42)
    spatial = model_module(name).build_model(shapes, 40, options).eval()
    with torch.no_grad():
        torch.testing.assert_close(spatial(*batch), baseline(*batch), rtol=0, atol=0)
    assert sum(p.numel() for p in spatial.parameters()) - sum(p.numel() for p in baseline.parameters()) == added

    manifest = json.loads((run / "artifacts/run.json").read_text(encoding="utf-8"))
    recipe = manifest["model_runs"][name]
    assert manifest["window_samples"] == [125, 250] and "window_sampling" not in manifest
    assert manifest["models"][name]["spatial_anchors"] == 8
    assert recipe["settings"]["SEED"] == 42 and recipe["splits"] == [{"test": 1, "train": [2, 3]}]
    folder = run / name
    state = torch.load(folder / "125pt_s01/artifacts/checkpoint.pt", weights_only=True)
    spatial.load_state_dict(state["model"])
    offset = spatial.spectral[0][0].offset
    assert torch.isfinite(offset).all() and offset.abs().max() > 0
    if name == "mtsnet_rank2":
        layer = spatial.spectral[0][0]
        assert layer.coefficients.abs().max() > 0
        # 去除增益方向后，每个虚拟通道的九电极 × 频点矩阵最多有两个独立方向。
        u = torch.nn.functional.normalize(layer.baseline.weight, dim=1)
        delta = layer.frequency_offset()
        orthogonal = delta - u * (u * delta).sum(1, keepdim=True)
        values = torch.linalg.svdvals(orthogonal)
        assert torch.all(values[:, 2] < 1e-5 * values[:, 0])
    with torch.no_grad(), np.load(folder / "artifacts/predictions.npz") as saved:
        assert saved["logits_250"].shape == saved["logits_125"].shape
        np.testing.assert_allclose(spatial(*batch).numpy(), saved["logits_125"][0], rtol=1e-5, atol=1e-6)
        legacy = mtsnet_spatial.build_model(shapes, 40, options).eval()
        legacy.load_state_dict(state["model"], strict=True)
        torch.testing.assert_close(legacy(*batch), spatial(*batch), atol=0, rtol=0)


if __name__ == "__main__":
    torch.set_num_threads(2)
    root = data.PROJECT_DIR / "smoke_test/output"
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as temp:
        check(Path(temp))
    print("CPU 验证通过：初始 logits 相同，空间权重已更新，留出被试预测与评估文件一致。")
