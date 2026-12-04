"""真实双窗检查倍频连接、共用训练与留出评估。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

import evaluate
import train
from configs import config
from data_preprocess import config as data


NAMES = ("spatial_harmonics", "shuffled_harmonics")


def check(directory):
    with np.load(data.OUTPUT_FILES[1]) as archive:
        subset = {k: archive[k] for k in archive.files if not k.startswith(("raw_", "eeg_"))}
        subset["subject_ids"] = subset["subject_ids"][:3]
        for k in ("labels", "block_ids"):
            subset[k] = subset[k][:40]
        for n in (125, 250):
            for kind in ("raw", "eeg"):
                key = f"{kind}_{n}"
                subset[key] = archive[key][:3, :40].copy()
    path = directory / "small.npz"
    np.savez(path, **subset)
    aligned, shuffled = [train.model_config(name) for name in NAMES]
    module = train.model_module(NAMES[0])
    assert module is train.model_module(NAMES[1])
    with (patch.object(data, "NUM_SUBJECTS", 3), patch.object(aligned, "EPOCHS", 1),
          patch.object(shuffled, "EPOCHS", 1), patch.multiple(config, DEVICE="cpu", LOSO_FOLDS=1,
                                                            WINDOW_MODE="fixed", SEED=42)):
        train.train_experiment(path, directory, NAMES, 1)
        evaluate.evaluate_experiment(path, directory, preprocess_id=1)
    for n in (125, 250):
        layouts = []
        params = []
        for name in NAMES:
            inputs, settings = train.model_window(module, subset, n, train.model_config(name).SETTINGS, None, 1)
            torch.manual_seed(42)
            model = module.build_model(train.input_shapes(inputs), 40, settings)
            layouts.append(model.indices.numpy())
            initial = dict((key, p.detach().clone()) for key, p in model.named_parameters())
            params.append(initial)
            fold = train.fold_directory(directory / name, n, 1)
            state = torch.load(fold / "artifacts/checkpoint.pt", weights_only=True, map_location="cpu")
            model.load_state_dict(state["model"])
            for key, p in model.named_parameters():
                assert p.isfinite().all() and not torch.equal(initial[key], p), key
            with torch.no_grad(), np.load(directory / name / "artifacts/predictions.npz") as saved:
                logits = model.eval()(torch.from_numpy(inputs[0][0]))
                torch.testing.assert_close(logits, torch.from_numpy(saved[f"logits_{n}"][0]))
        expected = subset["frequencies_hz"][:, None] * np.arange(1, 5)
        np.testing.assert_allclose(8 + layouts[0] * 0.2, expected, atol=1e-5)
        np.testing.assert_array_equal(layouts[0][:, 0], layouts[1][:, 0])
        assert np.all(layouts[0][:, 1:] != layouts[1][:, 1:])
        np.testing.assert_array_equal(np.sort(layouts[0], axis=0), np.sort(layouts[1], axis=0))
        torch.testing.assert_close(*params, rtol=0, atol=0)


if __name__ == "__main__":
    torch.set_num_threads(2)
    with TemporaryDirectory() as tmp:
        check(Path(tmp))
    print("真实与打乱倍频两组的双窗训练、连接、初始化及恢复评估均通过")
