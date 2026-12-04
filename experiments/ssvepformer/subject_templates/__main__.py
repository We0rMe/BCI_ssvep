"""以保存的 Spatial 留一折为基线，检验源被试刺激响应模型与固定等权融合。"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock

import evaluate
import train
from data_preprocess import config as data
from data_preprocess.features import window_features
from models import ssvepformer_spatial as spatial
from .response import (class_standardize, reference_design, response_scores, spectral_scores,
                       spectral_summary, summarize_subject, waveform_controls)
from .variation import repeated_responses, variation_scores


SPATIAL = "ssvepformer_spatial"
SETTINGS = {"harmonics": 4, "bandwidth_hz": 0.4, "shrinkage": 0.1, "temperature": 0.05,
            "fusion_weight": 0.5, "stimulus_onset_seconds": data.CUE_SECONDS}


@torch.inference_mode()
def run(archive, plan, source, output, mode):
    subjects = archive["subject_ids"].tolist()
    options = plan["models"][SPATIAL]
    experiment = plan["model_runs"][SPATIAL]
    splits = experiment["splits"]
    if (splits != train.loso_splits(subjects, len(subjects)) or plan.get("window_sampling")
            or plan.get("preprocess_id", 1) != 1 or experiment["settings"]["SEED"] != 42):
        raise ValueError("需要种子 42、预处理 1、全体被试固定窗 LOSO 的 Spatial 实验")
    fs = archive["sampling_rate_hz"].item()
    frequencies = torch.from_numpy(archive["frequencies_hz"]).double()
    phases = torch.from_numpy(archive["phases_rad"]).double()
    labels = torch.from_numpy(archive["labels"])
    blocks = torch.from_numpy(archive["block_ids"])
    if mode == "bank":
        distance = (frequencies[:, None] - frequencies) / SETTINGS["bandwidth_hz"]
        neighbors = torch.softmax(-0.5 * distance ** 2, dim=1).float()
    predictions, rows = {}, {}
    for count in plan["window_samples"]:
        eeg = torch.from_numpy(archive[f"eeg_{count}"])
        if mode in ("bank", "spectrum"):
            seconds = (torch.arange(count, dtype=torch.float64) + archive["window_start_sample"].item()) / fs
            design = reference_design(frequencies, phases, seconds - SETTINGS["stimulus_onset_seconds"], SETTINGS["harmonics"])
            inverse = torch.linalg.pinv(design.double()).float()
        if mode != "bank":
            bins = torch.fft.rfftfreq(count, 1 / fs)
            mask = (bins >= data.BANDPASS_HZ[0]) & (bins <= data.BANDPASS_HZ[1])
        if mode == "variation":
            summaries = [repeated_responses(trials, labels, blocks, len(frequencies), mask) for trials in eeg]
        elif mode != "bank":
            summaries = [spectral_summary(trials, labels, len(frequencies), mask) for trials in eeg]
        else:
            summaries = [summarize_subject(trials, labels, inverse) for trials in eeg]
        responses, covariance = (torch.stack(group) for group in zip(*summaries))
        window_scores = {}
        for split in splits:
            subject = split["test"]
            selected = [subjects.index(i) for i in split["train"]]
            query = eeg[subjects.index(subject)]
            if mode == "variation":
                scores = variation_scores(query, responses[selected], covariance[selected], mask, SETTINGS["shrinkage"])
            elif mode == "controls":
                scores = waveform_controls(query, responses[selected], covariance[selected], mask,
                                           SETTINGS["shrinkage"], SETTINGS["temperature"])
            elif mode == "spectrum":
                scores = spectral_scores(query, responses[selected], covariance[selected], design, inverse, mask,
                                         SETTINGS["shrinkage"], SETTINGS["temperature"])
            else:
                scores = response_scores(query, responses[selected], covariance[selected], design, neighbors,
                                         SETTINGS["shrinkage"], SETTINGS["temperature"])
            spectrum = torch.from_numpy(window_features(query.numpy(), fs, options))
            network = spatial.build_model([spectrum.shape[1:]], len(frequencies), options)
            path = train.fold_directory(source / SPATIAL, count, subject) / "artifacts/checkpoint.pt"
            state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            if not state["complete"] or state["epoch"] != experiment["settings"]["EPOCHS"]:
                raise ValueError(f"Spatial 训练未完成 {path}")
            network.load_state_dict(state["model"])
            backbone = network.eval()(spectrum)
            fraction = SETTINGS["fusion_weight"]
            scores.update({f"spatial_{name}": (1 - fraction) * class_standardize(backbone)
                           + fraction * class_standardize(value) for name, value in scores.items()})
            scores["spatial"] = backbone
            for name, value in scores.items():
                if not value.isfinite().all():
                    raise FloatingPointError(f"{name} 出现非有限分数")
                window_scores.setdefault(name, []).append(value.numpy())
                correct = int((value.argmax(1) == labels).sum())
                accuracy = correct / len(labels)
                rate = evaluate.itr(accuracy, len(frequencies), count / fs + experiment["settings"]["ITR_GAZE_SECONDS"])
                rows.setdefault(name, []).append(dict(samples=count, subject_id=subject, seed=42, correct=correct,
                                                      trials=len(labels), acc_percent=100 * accuracy, itr_bits_min=rate))
        for name, logits in window_scores.items():
            saved = predictions.setdefault(name, {"labels": labels.numpy(), "block_ids": archive["block_ids"]})
            saved[f"logits_{count}"] = np.stack(logits)
            saved[f"subject_ids_{count}"] = np.asarray([s["test"] for s in splits])
        print(f"{count} 点已完成 {len(splits)} 折", flush=True)
    for name in rows:
        evaluate.write_test_details(output / name, name, rows[name], predictions[name])
    evaluate.write_comparison(output, [(name, {**plan, "splits": splits}, result, []) for name, result in rows.items()])


def main():
    root = data.PROJECT_DIR / "results"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spatial-run", type=Path, default=root / SPATIAL)
    parser.add_argument("--run-dir", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--spectral-noise", dest="mode", action="store_const", const="spectrum",
                       help="比较带内谐波与实测波形、共享与逐频点噪声协方差")
    group.add_argument("--waveform-controls", dest="mode", action="store_const", const="controls",
                       help="比较逐频点标量与协方差、平均与逐人实测模板")
    group.add_argument("--subject-variation", dest="mode", action="store_const", const="variation",
                       help="独立重复块估计可迁移的被试间响应差异")
    parser.set_defaults(mode="bank")
    args = parser.parse_args()
    study = f"ssvep_response_{args.mode}"
    output = args.run_dir or root / study / "seed42"
    plan = json.loads((args.spatial_run / "artifacts/run.json").read_text(encoding="utf-8"))
    artifacts = output / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with FileLock(artifacts / "run.lock", timeout=0), data.OUTPUT_FILES[1].open("rb") as file:
        archive, digest = train.read_archive(file)
        with archive:
            if digest != plan["data_sha256"]:
                raise ValueError("本地固定窗数据与 Spatial 训练清单指纹不同")
            train.check_archive(archive, plan["window_samples"])
            settings = dict(SETTINGS)
            if args.mode == "variation":
                settings = {"band_hz": list(data.BANDPASS_HZ), "shrinkage": SETTINGS["shrinkage"],
                            "fusion_weight": SETTINGS["fusion_weight"], "source_blocks": [[1, 3, 5], [2, 4, 6]],
                            "shuffled_control": "cyclic_shift_one", "noise": "per_bin_unbiased_residual"}
            elif args.mode != "bank":
                del settings["bandwidth_hz"]
                settings.update(spectral_noise=True, band_hz=list(data.BANDPASS_HZ))
            if args.mode == "controls":
                settings["waveform_controls"] = True
            train.save_manifest(artifacts / "run.json", {"settings": settings, "spatial_run": str(args.spatial_run.resolve()),
                                                        "source_plan": plan, "data_sha256": digest})
            run(archive, plan, args.spatial_run, output, args.mode)


if __name__ == "__main__":
    main()
