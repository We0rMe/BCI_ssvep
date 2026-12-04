"""核对固定窗相位、类别顺序、EEG 主干及 A/B/C 的训练和权重恢复。"""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

import train
from experiments.ssvepformer.template_head import config as cfg
from configs import config, ssvepformer_config
from data_preprocess import config as data
from experiments.ssvepformer.template_head import __main__ as experiment
from experiments.ssvepformer.template_head import model as ssvep_match
from models import ssvepformer


def check_templates(archive, count):
    fs = archive["sampling_rate_hz"].item()
    frequencies, phases = archive["frequencies_hz"], archive["phases_rad"]
    for mode in ("B", "C"):
        settings = {**cfg.SETTINGS, "template_mode": mode}
        options = ssvep_match.window_settings(archive, count, settings, None)
        spectra = options["reference_spectra"]
        # 用逐类逐阶的直接复数内积，独立核对窗首 0.14 s、类别顺序和实虚部布局。
        seconds = np.arange(count) / fs
        for label, (frequency, phase) in enumerate(zip(frequencies, phases, strict=True)):
            for harmonic in range(1, 5):
                hz = harmonic * frequency
                wave = np.sin(2 * np.pi * hz * (seconds + 0.14) + (harmonic * phase if mode == "C" else 0))
                expected = np.mean(wave * np.exp(-2j * np.pi * hz * seconds))
                index = round((hz - 8.0) / 0.2)
                actual = spectra[label, harmonic - 1]
                np.testing.assert_allclose(actual[[index, index + 281]], [expected.real, expected.imag], atol=1e-6)


def run_check(directory):
    path = directory / "benchmark.npz"
    with np.load(data.OUTPUT_FILES[1], allow_pickle=False) as archive:
        keep = np.array([0, 1, 8, 39])
        arrays = {key: archive[key] for key in archive.files if not key.startswith(("raw_", "eeg_"))}
        arrays["subject_ids"] = arrays["subject_ids"][:3]
        for key in ("labels", "block_ids"):
            arrays[key] = arrays[key][keep]
        for count in (125, 250):
            check_templates(archive, count)
            for kind in ("raw", "eeg"):
                key = f"{kind}_{count}"
                arrays[key] = archive[key][:3, keep]
    np.savez(path, **arrays)

    with (patch.object(data, "OUTPUT_FILES", {1: path}),
          patch.object(data, "NUM_SUBJECTS", 3),
          patch.multiple(config, DEVICE="cpu", LOSO_FOLDS=1, WINDOW_MODE="random"),
          patch.multiple(cfg, EPOCHS=1, SETTINGS=cfg.SETTINGS.copy()),
          patch.object(sys, "argv", ["ssvep_match", "--run-dir", str(directory)])):
        experiment.main()

    with np.load(path) as archive:
        for mode in ("A", "B", "C"):
            folder = directory / mode
            manifest = json.loads((folder / "artifacts/run.json").read_text(encoding="utf-8"))
            settings = manifest["models"]["ssvep_match"]
            assert settings["template_mode"] == mode and "window_sampling" not in manifest
            assert manifest["model_runs"]["ssvep_match"]["splits"] == [{"test": 1, "train": [2, 3]}]
            model_dir = folder / "ssvep_match"
            with np.load(model_dir / "artifacts/predictions.npz") as predictions:
                for count in (125, 250):
                    inputs, options = train.model_window(ssvep_match, archive, count, settings, None, 1)
                    shapes = train.input_shapes(inputs)
                    torch.manual_seed(42)
                    model = ssvep_match.build_model(shapes, 40, options)
                    torch.manual_seed(42)
                    base = ssvepformer.build_model(shapes, 40, ssvepformer_config.SETTINGS)
                    base.classifier[-1] = torch.nn.Identity()
                    torch.testing.assert_close(model.eeg.state_dict(), base.state_dict(), rtol=0, atol=0)
                    initial = {name: p.detach().clone() for name, p in model.named_parameters()}
                    state = torch.load(train.fold_directory(model_dir, count, 1) / "artifacts/checkpoint.pt",
                                       weights_only=True)
                    model.load_state_dict(state["model"])
                    for name, p in model.named_parameters():
                        assert torch.isfinite(p).all() and not torch.equal(initial[name], p), name
                    model.eval()
                    with torch.no_grad():
                        logits = model(torch.from_numpy(inputs[0][0]))
                    assert logits.shape == (len(archive["labels"]), 40)
                    torch.testing.assert_close(logits, torch.from_numpy(predictions[f"logits_{count}"][0]))


if __name__ == "__main__":
    torch.set_num_threads(2)
    with TemporaryDirectory() as temp:
        run_check(Path(temp))
    print("A/B/C 两种窗长的相位、主干初始化、训练与恢复评估均通过")
