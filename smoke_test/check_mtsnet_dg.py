"""验证梯度、按被试排除、断点续训及正式评估入口。小数据只用于检验实现。"""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

import train
from configs import config
from data_preprocess import config as data
from experiments.mtsnet_dg import __main__ as experiment, config as cfg, model as dg
from models import mtsnet
from smoke_test import check_gpu


def check_gradients(inputs, labels, options):
    shapes = train.input_shapes(inputs)
    batch = tuple(torch.from_numpy(value[1, :4]) for value in inputs)
    targets = torch.from_numpy(labels[:4])
    torch.manual_seed(17)
    base = mtsnet.build_model(shapes, 40, options)
    ce = dg.build_model(shapes, 40, dict(options, objective="ce"))
    ce.load_state_dict(base.state_dict(), strict=True)
    torch.manual_seed(14)
    logits = base(*batch)
    loss = F.cross_entropy(logits, targets)
    loss.backward()
    torch.manual_seed(14)
    actual = ce(*batch)
    ce_loss = dg.joint_loss(actual, targets, {"objective": "ce"})
    ce_loss.backward()
    for objective in ("adversarial", "prototype"):
        with np.testing.assert_raises_regex(ValueError, "fixed_training_loader"):
            dg.joint_loss(actual, targets, {"objective": objective})
    for left, right in [(actual, logits), (ce_loss, loss), *zip(ce.parameters(), base.parameters(), strict=True)]:
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    for left, right in zip(ce.parameters(), base.parameters(), strict=True):
        torch.testing.assert_close(left.grad, right.grad, rtol=0, atol=0)

    options = dict(options, objective="adversarial", num_sources=2)
    adv = dg.build_model(shapes, 40, options).eval()
    groups = torch.tensor([0, 1, 1, 0])
    output = adv(*batch, groups)
    direct = adv.subject_head(adv.encode_features(*batch))
    parameters = [adv.classifier[2].weight, adv.subject_head.weight]
    reversed_grads = torch.autograd.grad(F.cross_entropy(output["subject_logits"], groups), parameters)
    direct_grads = torch.autograd.grad(F.cross_entropy(direct, groups), parameters)
    torch.testing.assert_close(output["subject_logits"], direct)
    assert all(grad.abs().max() > 0 for grad in direct_grads)
    torch.testing.assert_close(reversed_grads[0], -options["adversarial_weight"] * direct_grads[0])
    torch.testing.assert_close(reversed_grads[1], direct_grads[1])


def check_bank(inputs, labels, ids, options):
    split = {"test": int(ids[0]), "train": [int(ids[2]), int(ids[1])]}
    recipe = dict(train.training_settings(cfg), BATCH_SIZE=13)
    device = torch.device("cpu")
    rng = torch.Generator().manual_seed(4)
    loader = train.fixed_training_loader(dg, options, inputs, labels, ids, split, recipe, device, rng)
    # 模拟清单来自更大的原始数据集，实际模型维度仍由本折训练名单确定。
    model = train.build_fold_model(dg, train.input_shapes(inputs), 40, dict(options, num_sources=34), split)
    assert model.num_sources == 2
    state = torch.get_rng_state()
    shuffle = rng.get_state()
    dg.prepare_epoch(model, loader, device)
    assert model.training and "prototypes" not in model.state_dict()
    assert torch.equal(state, torch.get_rng_state()) and torch.equal(shuffle, rng.get_state())
    model.eval()
    with torch.no_grad():
        # 两个源被试时每个类的原型完全由另一个人决定。用原始数组独立核对全部 40 类。
        for group, peer in enumerate([1, 2]):
            args = [torch.from_numpy(value[peer]) for value in inputs]
            features = model.encode_features(*args)
            means = torch.stack([features[labels == y].mean(0) for y in range(40)])
            torch.testing.assert_close(model.prototypes[group], F.normalize(means), atol=2e-6, rtol=2e-5)
        args = [torch.from_numpy(value[2, :3]) for value in inputs]
        groups = torch.zeros(3, dtype=torch.long)
        scores = model(*args, groups)["prototype_logits"]
        expected = F.normalize(model.encode_features(*args)) @ model.prototypes[0].T
        torch.testing.assert_close(scores, expected / options["temperature"])
    options = dict(options, shuffle_prototype_groups=True)
    pseudo = dg.source_groups(options, split["train"], labels, 42)
    assert not np.array_equal(pseudo, loader.dataset.tensors[-2].view(2, -1).numpy())
    np.testing.assert_array_equal(pseudo, dg.source_groups(options, split["train"], labels, 42))
    for y in range(40):
        np.testing.assert_array_equal(np.bincount(pseudo[:, labels == y].ravel()), [2, 2])


def run_check(directory):
    path = directory / "benchmark.npz"
    with np.load(data.OUTPUT_FILES[1]) as archive:
        sample = {key: archive[key] for key in archive.files if not key.startswith(("eeg_", "raw_"))}
        sample["subject_ids"] = archive["subject_ids"][:3]
        for key in ("labels", "block_ids"):
            sample[key] = archive[key][:80]
        for count in (125, 250):
            for kind in ("raw", "eeg"):
                key = f"{kind}_{count}"
                sample[key] = archive[key][:3, :80].copy()
    np.savez(path, **sample)
    inputs, options = train.model_window(dg, sample, 125, cfg.SETTINGS, None, 1)
    check_gradients(inputs, sample["labels"], options)
    check_bank(inputs, sample["labels"], sample["subject_ids"], options)

    # 入口集成测试保留两个真实窗长、40 个类别和 dropout，缩短主干和轮数。
    settings = dict(cfg.SETTINGS, branch_depth=0, fusion_depth=0)
    arms = ["ce", "adversarial", "prototype", "prototype_shuffled"]

    def run(folder, *extra):
        argv = ["mtsnet_dg", "--run-dir", str(folder), *extra]
        with patch.object(sys, "argv", argv):
            experiment.main()

    full, resumed = directory / "full", directory / "resumed"
    with (patch.object(data, "OUTPUT_FILES", {1: path}), patch.object(data, "NUM_SUBJECTS", 3),
          patch.multiple(config, DEVICE="cpu", SEED=43, LOSO_FOLDS=1, WINDOW_MODE="random"),
          patch.multiple(cfg, EPOCHS=2, SETTINGS=settings)):
        # 走正式 --preflight 分发、折内加载器和优化步骤，只把执行设备替换为 CPU。
        with (patch.multiple(config, DEVICE="cuda", GPU_WARMUP_BATCHES=1, GPU_PROBE_BATCHES=1),
              patch.object(check_gpu, "configure_runtime", return_value=(torch.device("cpu"), [])),
              patch.object(cfg, "BATCH_SIZE", 16)):
            run(full, "--preflight", "--objectives", *arms)
        for arm in arms:
            path = full / arm / "preflight/gpu_report.json"
            report = json.loads(path.read_text(encoding="utf-8"))["models"]["mtsnet_dg"]
            assert report["objective"] == ("prototype" if arm == "prototype_shuffled" else arm)
            for count in ("125", "250"):
                window = report["windows"][count]
                assert window["loss_and_gradients_finite"]
                assert window["logits_per_device"]["cpu"]["shape"] == [16, 40]
        run(full)
        write_epoch = train.write_epoch

        def interrupt(*args):
            write_epoch(*args)
            raise InterruptedError

        with patch.object(train, "write_epoch", interrupt):
            try:
                run(resumed, "--objectives", "prototype")
            except InterruptedError:
                pass
        run(resumed, "--objectives", "prototype")
        run(resumed, "--objectives", "prototype", "--evaluate-only")
        for arm in arms:
            folder = full / arm
            manifest = json.loads((folder / "artifacts/run.json").read_text(encoding="utf-8"))
            assert manifest["model_runs"]["mtsnet_dg"]["settings"]["SEED"] == 42
            recorded = manifest["models"]["mtsnet_dg"]
            assert recorded["objective"] == ("prototype" if arm == "prototype_shuffled" else arm)
            assert recorded["shuffle_prototype_groups"] == (arm == "prototype_shuffled")
            assert manifest.get("preprocess_id", 1) == 1 and "window_sampling" not in manifest
            with np.load(folder / "mtsnet_dg/artifacts/predictions.npz") as saved:
                for count in (125, 250):
                    inputs, options = train.model_window(dg, sample, count, recorded, None, 1)
                    model = dg.build_model(train.input_shapes(inputs), 40, options).eval()
                    relative = Path("mtsnet_dg") / f"{count}pt_s01/artifacts/checkpoint.pt"
                    state = torch.load(folder / relative, weights_only=True)
                    model.load_state_dict(state["model"])
                    with torch.no_grad():
                        logits = model(*(torch.from_numpy(v[0, :1]) for v in inputs))
                    np.testing.assert_allclose(logits[0], saved[f"logits_{count}"][0, 0], atol=1e-5, rtol=1e-5)
                    if arm == "prototype":
                        restored = torch.load(resumed / arm / relative, weights_only=True)
                        for key in ("model", "optimizer", "shuffle_rng", "torch_rng"):
                            torch.testing.assert_close(state[key], restored[key], atol=0, rtol=0)


if __name__ == "__main__":
    torch.set_num_threads(2)
    with TemporaryDirectory() as temp:
        run_check(Path(temp))
    print("CPU 验证通过：基线等价、梯度反转、排除本人、分组消融、断点恢复及两个窗长的独立推断。")
