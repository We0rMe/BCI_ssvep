"""真实 S01 折教师、少量真实试次，验证蒸馏训练和学生独立推理。"""

from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

import evaluate
import train
from configs import mtsnet_config
from data_preprocess import config as data_config
from experiments.mtsnet_distill import runner as kd
from models import mtsnet


def main():
    torch.set_num_threads(2)
    device = torch.device("cpu")
    root = data_config.PROJECT_DIR
    with data_config.OUTPUT_FILES[1].open("rb") as file:
        archive, digest = train.read_archive(file)
        with archive:
            train.archive_method(archive, 1)
            expected = train.loso_splits(archive["subject_ids"], 1)
            options, epochs, paths, _ = kd.teacher_sources(root / "results/mtsnet_constant_std", digest, expected)
            # 训练只抽本折的 S02、S03。用逆序被试检查配对不依赖物理行号。
            subjects = archive["subject_ids"][:3]
            labels = archive["labels"][:3]
            sample = {"sampling_rate_hz": archive["sampling_rate_hz"], "labels": labels,
                      "subject_ids": subjects, "block_ids": archive["block_ids"][:3]}
            for count in (kd.STUDENT, kd.TEACHER):
                sample[f"eeg_{count}"] = archive[f"eeg_{count}"][:3, :3].copy()

    student_options = mtsnet_config.SETTINGS
    short = train.prepare_inputs(mtsnet, sample, kd.STUDENT, student_options)
    long = train.prepare_inputs(mtsnet, sample, kd.TEACHER, options)
    split = {"train": [3, 2], "test": 1}
    recipe = dict(train.training_settings(mtsnet_config), BATCH_SIZE=3, EPOCHS=2)
    loader = partial(kd.paired_loader, short=short, long=long, labels=labels, subjects=subjects, split=split,
                     device=device, batch_size=3, options=options, checkpoint=paths[1], teacher_epochs=epochs)
    eeg, _, soft, hard = loader(torch.Generator()).dataset.tensors
    np.testing.assert_array_equal(hard.numpy(), np.tile(labels, 2))
    np.testing.assert_array_equal(eeg.numpy(), short[0][[2, 1]].reshape(6, 9, kd.STUDENT))
    teacher = mtsnet.build_model(train.input_shapes(long), 40, options)
    teacher.load_state_dict(torch.load(paths[1], map_location="cpu", weights_only=True)["model"])
    teacher.eval()
    with torch.no_grad():
        for i, subject in enumerate(split["train"]):
            expected_scores = teacher(*(torch.from_numpy(v[subject - 1]) for v in long))
            torch.testing.assert_close(soft[i * 3:i * 3 + 3], expected_scores)
    del teacher

    output = root / "smoke_test/output/mtsnet_distill"
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        reference = Path(tmp) / "reference"
        resumed = Path(tmp) / "resumed/mtsnet"
        plan = train.training_plan(mtsnet, student_options, 2)

        def fit(directory):
            fold = train.fold_directory(directory, kd.STUDENT, 1)
            train.train_fold(mtsnet, student_options, plan, recipe, short, labels, subjects, split,
                             fold, device, [], make_loader=loader, step=kd.distill_step)
            return torch.load(fold / "artifacts/checkpoint.pt", map_location="cpu", weights_only=True)["model"]

        continuous = fit(reference)
        write = train.write_epoch

        def interrupt(fold, history, state):
            write(fold, history, state)
            raise InterruptedError

        with patch.object(train, "write_epoch", interrupt):
            try:
                fit(resumed)
            except InterruptedError:
                pass
        restored = fit(resumed)
        torch.testing.assert_close(continuous, restored, atol=0, rtol=0)
        student = mtsnet.build_model(train.input_shapes(short), 40, student_options)
        student.load_state_dict(restored)
        student.eval()
        # 模拟在线端：只传 S01 的一个滤波短窗和采样率。
        one = {"eeg_125": sample["eeg_125"][:1, :1], "sampling_rate_hz": sample["sampling_rate_hz"]}
        inputs = mtsnet.prepare_inputs(one, kd.STUDENT, student_options)
        with torch.no_grad():
            online = student(*(torch.from_numpy(v[0]) for v in inputs)).numpy()
        evaluation = dict(protocol="loso_final_epoch", models={"mtsnet": student_options}, splits=[split],
                          settings=recipe, window_samples=[kd.STUDENT], sampling_rate_hz=250, num_classes=40)
        del sample["eeg_250"]
        evaluate.evaluate_model("mtsnet", sample, evaluation, resumed, resumed, device, [])
        with np.load(resumed / "artifacts/predictions.npz") as prediction:
            np.testing.assert_allclose(online[0], prediction["logits_125"][0, 0], atol=1e-5, rtol=1e-5)
    summary = "CPU 冒烟通过：教师软标签配对、断点恢复、单个 500 ms 窗独立推理与离线评估一致。"
    train.save_text(output / "cpu_report.txt", summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
