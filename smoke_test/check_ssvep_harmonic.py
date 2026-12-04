"""在真实固定窗上对照直接复数投影，检查初始化、支路学习与留出折评估。"""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

import train
from experiments.ssvepformer.harmonic_residual import config as cfg
from configs import config
from data_preprocess import config as data
from experiments.ssvepformer.harmonic_residual import __main__ as experiment
from experiments.ssvepformer.harmonic_residual import model as harmonic
from models import ssvepformer


def check(directory):
    path = directory / "small.npz"
    with np.load(data.OUTPUT_FILES[1]) as archive:
        subset = {key: archive[key] for key in archive.files if not key.startswith(("raw_", "eeg_"))}
        subset["subject_ids"] = subset["subject_ids"][:3]
        for key in ("labels", "block_ids"):
            subset[key] = subset[key][:8]
        for count in (125, 250):
            for prefix in ("eeg", "raw"):
                key = f"{prefix}_{count}"
                subset[key] = archive[key][:3, :8].copy()
    np.savez(path, **subset)
    with (patch.object(data, "OUTPUT_FILES", {1: path}), patch.object(data, "NUM_SUBJECTS", 3),
          patch.multiple(config, DEVICE="cpu", LOSO_FOLDS=1, WINDOW_MODE="random"),
          patch.object(cfg, "EPOCHS", 2),
          patch.object(sys, "argv", ["ssvep_harmonic", "--run-dir", str(directory)])):
        experiment.main()
        assert config.WINDOW_MODE == "random"

    for mode in ("amplitude", "phase"):
        model_dir = directory / mode / "ssvep_harmonic"
        with np.load(model_dir / "artifacts/predictions.npz") as predictions:
            for count in (125, 250):
                settings = {**cfg.SETTINGS, "evidence_mode": mode}
                inputs, options = train.model_window(harmonic, subset, count, settings, None, 1)
                shapes = train.input_shapes(inputs)
                x = torch.from_numpy(inputs[0][0])
                torch.manual_seed(42)
                net = harmonic.build_model(shapes, 40, options).eval()
                torch.manual_seed(42)
                base = ssvepformer.build_model(shapes, 40, cfg.SETTINGS).eval()
                with torch.no_grad():
                    torch.testing.assert_close(net(x), base(x), rtol=0, atol=0)
                    amp, phase = net.candidate_features(x)
                time = np.arange(count) / 250 + 0.14
                orders = np.arange(1, 5)
                angle = orders[None, :, None] * (
                    2 * np.pi * subset["frequencies_hz"][:, None, None] * time + subset["phases_rad"][:, None, None])
                projection = np.einsum("bet,kht->bkeh", subset[f"eeg_{count}"][0], np.exp(-1j * angle)) / count
                projection /= np.sqrt(np.mean(abs(projection) ** 2, axis=(1, 2, 3), keepdims=True))
                np.testing.assert_allclose(amp, abs(projection).reshape(8, 40, 36), atol=1e-5)
                if phase is not None:
                    expected = np.concatenate([part.reshape(8, 40, 36) for part in (projection.real, projection.imag)], axis=-1)
                    np.testing.assert_allclose(phase, expected, atol=3e-5)
                state = torch.load(train.fold_directory(model_dir, count, 1) / "artifacts/checkpoint.pt",
                                   weights_only=True)
                net.load_state_dict(state["model"])
                assert torch.count_nonzero(net.readout.weight)
                if mode == "phase":
                    assert torch.count_nonzero(net.phase_shift)
                with torch.no_grad():
                    logits = net(x)
                    assert torch.isfinite(logits).all() and not torch.equal(logits, net.backbone(x))
                    torch.testing.assert_close(logits, torch.from_numpy(predictions[f"logits_{count}"][0]))


if __name__ == "__main__":
    torch.set_num_threads(2)
    with TemporaryDirectory() as temp:
        check(Path(temp))
    print("两种模式的直接投影、基线输出、训练和恢复评估均通过")
