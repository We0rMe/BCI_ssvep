"""用同一 LOSO 折的长窗 MTSNet 教师训练短窗学生。"""

import argparse
import csv
import hashlib
import json
from functools import partial
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

import evaluate
import train
from configs import config, mtsnet_config
from data_preprocess import config as data_config
from models import mtsnet
from smoke_test.check_gpu import probe


STUDENT = 125
TEACHER = 250
TEMPERATURE = 2.0
SOFT_WEIGHT = 0.5
ROOT = data_config.PROJECT_DIR


def distill_step(network, batch, device, optimizer, auxiliary_loss=None, band=None):
    eeg, spectrum, teacher_logits, labels = batch
    teacher_logits = teacher_logits.to(device, non_blocking=True)

    def loss(student_logits, targets):
        soft = F.kl_div(F.log_softmax(student_logits / TEMPERATURE, dim=-1),
                        F.softmax(teacher_logits / TEMPERATURE, dim=-1), reduction="batchmean")
        return (1 - SOFT_WEIGHT) * F.cross_entropy(student_logits, targets) + SOFT_WEIGHT * TEMPERATURE**2 * soft

    return train.batch_step(network, (eeg, spectrum, labels), device, optimizer, loss)


def paired_loader(shuffle, *, short, long, labels, subjects, split, device, batch_size, options, checkpoint,
                  teacher_epochs):
    selected = split["train"]
    # 两个 loader 均按同一被试列表和原试次顺序排列，软标签配对完成后才打乱。
    long_loader = train.subject_loader(long, labels, subjects, selected, batch_size, device)
    with torch.random.fork_rng(devices=[]):
        teacher = mtsnet.build_model(train.input_shapes(long), data_config.NUM_CLASSES, options).to(device)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if not state["complete"] or state["epoch"] != teacher_epochs:
            raise ValueError(f"教师未完成既定轮数：{checkpoint}")
        teacher.load_state_dict(state["model"])
        del state
        scores = evaluate.predict(teacher, long_loader, device)
    short_loader = train.subject_loader(short, labels, subjects, selected, batch_size, device)
    eeg, spectrum, targets = short_loader.dataset.tensors
    dataset = TensorDataset(eeg, spectrum, torch.from_numpy(scores), targets)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=shuffle, pin_memory=device.type == "cuda")


def teacher_sources(folder, digest, splits):
    manifest = json.loads((folder / "artifacts/run.json").read_text(encoding="utf-8"))
    if (manifest["protocol"] != "loso_final_epoch" or manifest["data_sha256"] != digest
            or manifest.get("preprocess_id", 1) != 1 or manifest.get("window_sampling")
            or TEACHER not in manifest["window_samples"] or manifest["num_classes"] != data_config.NUM_CLASSES):
        raise ValueError("教师实验须使用同一数据文件、预处理 1、固定长窗和末轮 LOSO 权重")
    run = manifest["model_runs"]["mtsnet"]
    options = manifest["models"]["mtsnet"]
    if options["input_type"] != "complex" or not options.get("standardize_trials"):
        raise ValueError("本实验需要逐试次标准化和复频谱输入的教师")
    teacher_splits = {s["test"]: s for s in run["splits"]}
    paths, hashes = {}, {}
    for split in splits:
        sid = split["test"]
        if teacher_splits.get(sid) != split:
            raise ValueError(f"S{sid} 的教师训练被试与学生划分不符")
        path = train.fold_directory(folder / "mtsnet", TEACHER, sid) / "artifacts/checkpoint.pt"
        with path.open("rb") as file:
            hashes[str(sid)] = hashlib.file_digest(file, "sha256").hexdigest()
        paths[sid] = path
    return options, run["settings"]["EPOCHS"], paths, hashes


def run(teacher_dir, run_dir, preflight):
    if preflight and config.DEVICE != "cuda":
        raise ValueError("GPU 预热需要 DEVICE 为 cuda")
    device, ids = train.configure_runtime(config.CUDA_DEVICE_IDS[:1])
    recipe = train.training_settings(mtsnet_config)
    options = mtsnet_config.SETTINGS
    epochs = recipe["EPOCHS"]
    runtime = train.runtime_details(device, ids)
    artifacts = run_dir / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    with FileLock(artifacts / "run.lock", timeout=0), data_config.OUTPUT_FILES[1].open("rb") as file:
        archive, digest = train.read_archive(file)
        with archive:
            train.archive_method(archive, 1)
            train.check_archive(archive, (STUDENT, TEACHER))
            subjects, labels = archive["subject_ids"], archive["labels"]
            splits = train.loso_splits(subjects, 1 if preflight else recipe["LOSO_FOLDS"])
            teacher_options, teacher_epochs, paths, hashes = teacher_sources(teacher_dir, digest, splits)
            plan = train.training_plan(mtsnet, options, epochs)
            manifest = {
                "protocol": "loso_final_epoch", "preprocess_id": 1, "data_sha256": digest,
                "sampling_rate_hz": archive["sampling_rate_hz"].item(), "num_classes": data_config.NUM_CLASSES,
                "model_order": ["mtsnet"], "models": {"mtsnet": options}, "window_samples": [STUDENT],
                "model_runs": {"mtsnet": {"settings": recipe, "splits": splits, "runtime": runtime}},
                "model_devices": {"mtsnet": ids}, "training_plans": {"mtsnet": plan},
                "distillation": {"teacher_dir": str(teacher_dir.resolve()), "teacher_samples": TEACHER,
                                 "teacher_settings": teacher_options, "teacher_checkpoint_sha256": hashes,
                                 "temperature": TEMPERATURE, "soft_weight": SOFT_WEIGHT},
            }
            if not preflight:
                train.save_manifest(artifacts / "run.json", manifest)
            short = train.prepare_inputs(mtsnet, archive, STUDENT, options)
            long = train.prepare_inputs(mtsnet, archive, TEACHER, teacher_options)
            scores, seconds = [], 0.
            for split in splits:
                sid = split["test"]
                make_loader = partial(paired_loader, short=short, long=long, labels=labels, subjects=subjects,
                                      split=split, device=device, batch_size=recipe["BATCH_SIZE"], options=teacher_options,
                                      checkpoint=paths[sid], teacher_epochs=teacher_epochs)
                if preflight:
                    report = probe(mtsnet, options, short, labels, subjects, split, device, ids, recipe,
                                   make_loader=make_loader, step=distill_step)
                    train.save_text(run_dir / "gpu_report.json", json.dumps({"runtime": runtime, **report}, indent=2))
                    return
                folder = train.fold_directory(run_dir / "mtsnet", STUDENT, sid)
                acc, elapsed = train.train_fold(mtsnet, options, plan, recipe, short, labels, subjects, split,
                                                folder, device, ids, make_loader=make_loader, step=distill_step)
                scores.append(acc)
                seconds += elapsed
            train.write_training_report(run_dir / "mtsnet", "mtsnet", manifest["sampling_rate_hz"],
                                        [(STUDENT, scores, seconds)])


def compare_baseline(run_dir, baseline_dir):
    def accuracies(folder):
        with (folder / "mtsnet/artifacts/test_by_subject.csv").open(encoding="utf-8") as file:
            return {int(r["subject_id"]): float(r["acc_percent"]) for r in csv.DictReader(file)
                    if int(r["samples"]) == STUDENT}

    if not (baseline_dir / "mtsnet/artifacts/test_by_subject.csv").is_file():
        print("基线逐被试 CSV 未找到，学生的完整评估已保存。")
        return
    baseline = accuracies(baseline_dir)
    current = accuracies(run_dir)
    if not current:
        return
    changes = np.array([acc - baseline[sid] for sid, acc in current.items()])
    message = (f"\n## 500 ms 配对比较\n\n相对 {baseline_dir.name}，{len(changes)} 名被试 ACC 的"
               f"平均变化为 {changes.mean():+.2f} 个百分点，中位变化为 {np.median(changes):+.2f} 个百分点。"
               f"提高 {sum(changes > 0)} 人，持平 {sum(changes == 0)} 人，下降 {sum(changes < 0)} 人。\n")
    path = run_dir / "report.md"
    train.save_text(path, path.read_text(encoding="utf-8") + message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-dir", type=Path, default=ROOT / "results/mtsnet_constant_std")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "results/mtsnet_distill")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true", help="仅运行首折真实 GPU 训练 batch")
    mode.add_argument("--evaluate-only", action="store_true", help="仅评估已保存的学生")
    args = parser.parse_args()
    if args.preflight:
        run(args.teacher_dir, ROOT / "smoke_test/output/mtsnet_distill", True)
        return
    if not args.evaluate_only:
        run(args.teacher_dir, args.run_dir, False)
    manifest = json.loads((args.run_dir / "artifacts/run.json").read_text(encoding="utf-8"))
    baseline_dir = Path(manifest["distillation"]["teacher_dir"])
    evaluate.evaluate_experiment(data_config.OUTPUT_FILES[1], args.run_dir, preprocess_id=1)
    compare_baseline(args.run_dir, baseline_dir)
