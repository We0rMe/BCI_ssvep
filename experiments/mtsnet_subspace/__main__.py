"""运行固定窗 LOSO 的源响应子空间实验，复用 seed 42 MTSNet Spatial 的折外预测。"""

import argparse
import json

import numpy as np
import torch
from filelock import FileLock

import evaluate
import train
from data_preprocess import config as data
from configs.mtsnet_lda_config import LDA_SETTINGS
from models.mtsnet_lda import fusion_scores
from .decoder import block_indices, fit_temporal_subspace, harmonic_basis, score_trials, summarize_source
from .lda_controls import discriminant_folds


SEED = 42
BACKBONE = "mtsnet_spatial"
SETTINGS = {"harmonics": 4, "rank": 2, "shrinkage": 0.1, "fusion_weight": 0.5}
SIGNED_SETTINGS = LDA_SETTINGS


def subspace_folds(eeg, indices, splits, subjects, basis):
    summaries = [summarize_source(trials, indices, basis) for trials in eeg]
    responses, scatter = (torch.stack(items) for items in zip(*summaries))
    for split in splits:
        source_rows = [subjects.index(s) for s in split["train"]]
        source_responses = responses[source_rows]
        paired = fit_temporal_subspace(source_responses, basis, SETTINGS["rank"])
        mispaired = fit_temporal_subspace(source_responses, basis, SETTINGS["rank"], mispair=True)
        yield score_trials(eeg[subjects.index(split["test"])], paired, mispaired, basis,
                           scatter[source_rows].mean(0), SETTINGS["shrinkage"])


@torch.inference_mode()
def evaluate_windows(archive, plan, predictions, output, signed):
    subjects = archive["subject_ids"].tolist()
    labels = torch.from_numpy(archive["labels"])
    blocks = torch.from_numpy(archive["block_ids"])
    frequencies = torch.from_numpy(archive["frequencies_hz"]).double()
    phases = torch.from_numpy(archive["phases_rad"]).double()
    indices = block_indices(labels, blocks, len(frequencies))
    run = plan["model_runs"][BACKBONE]
    splits = train.loso_splits(subjects, len(subjects))
    fs = archive["sampling_rate_hz"].item()
    counts = archive["window_samples"].tolist()
    if (run["splits"] != splits or run["settings"]["SEED"] != SEED or plan.get("window_sampling")
            or plan.get("preprocess_id", 1) != 1 or plan["window_samples"] != counts
            or plan["num_classes"] != len(frequencies) or plan["sampling_rate_hz"] != fs):
        raise ValueError("主干须使用相同的预处理 1、固定双窗、完整 LOSO 和种子 42")
    for key in ("labels", "block_ids"):
        if not np.array_equal(archive[key], predictions[key]):
            raise ValueError(f"预测的试次顺序不符 {key}")
    saved, rows = {}, {}
    for count in counts:
        if not np.array_equal(subjects, predictions[f"subject_ids_{count}"]):
            raise ValueError("主干预测中的被试顺序不符")
        backbone = torch.from_numpy(predictions[f"logits_{count}"])
        if backbone.shape != (len(subjects), len(labels), len(frequencies)) or not backbone.isfinite().all():
            raise ValueError("主干预测维度有误或有非有限值")
        eeg = torch.from_numpy(archive[f"eeg_{count}"])
        if signed:
            freq = torch.fft.rfftfreq(count, 1 / fs)
            low, high = SIGNED_SETTINGS["band_hz"]
            scores_by_fold = discriminant_folds(eeg, indices, splits, subjects, (freq >= low) & (freq <= high),
                                                SIGNED_SETTINGS)
        else:
            seconds = (torch.arange(count, dtype=torch.float64) + archive["window_start_sample"].item()) / fs
            basis = harmonic_basis(frequencies, phases, seconds - data.CUE_SECONDS, SETTINGS["harmonics"])
            scores_by_fold = subspace_folds(eeg, indices, splits, subjects, basis)
        window_scores = {}
        for split, scores in zip(splits, scores_by_fold, strict=True):
            query_row = subjects.index(split["test"])
            base_scores = backbone[query_row]
            weight = (SIGNED_SETTINGS if signed else SETTINGS)["fusion_weight"]
            scores.update({f"fusion_{name}": fusion_scores(base_scores, value, weight)
                           for name, value in scores.items()})
            scores[BACKBONE] = base_scores
            for name, value in scores.items():
                if not value.isfinite().all():
                    raise FloatingPointError(f"{name} 的预测有非有限值")
                correct = int((value.argmax(-1) == labels).sum())
                accuracy = correct / len(labels)
                duration = count / fs + run["settings"]["ITR_GAZE_SECONDS"]
                rows.setdefault(name, []).append(dict(samples=count, subject_id=split["test"], seed=SEED,
                    correct=correct, trials=len(labels), acc_percent=100 * accuracy,
                    itr_bits_min=evaluate.itr(accuracy, len(frequencies), duration)))
                window_scores.setdefault(name, []).append(value.numpy())
        for name, values in window_scores.items():
            by_window = saved.setdefault(name, {"labels": labels.numpy(), "block_ids": blocks.numpy()})
            by_window[f"logits_{count}"] = np.stack(values)
            by_window[f"subject_ids_{count}"] = np.asarray(subjects)
    for name, values in saved.items():
        evaluate.write_test_details(output / name, name, rows[name], values)
    evaluate.write_comparison(output, [(name, {**plan, "splits": splits}, items, []) for name, items in rows.items()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signed", action="store_true", help="保留复频谱正负号，拟合源域线性判别读出")
    args = parser.parse_args()
    root = data.PROJECT_DIR / "results"
    source = root / BACKBONE / f"seed{SEED}"
    output = (root / "mtsnet_lda" / "controls" if args.signed else root / "mtsnet_subspace") / f"seed{SEED}"
    artifacts = output / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    plan = json.loads((source / "artifacts/run.json").read_text(encoding="utf-8"))
    torch.set_num_threads(4)
    with FileLock(artifacts / "run.lock", timeout=0), data.OUTPUT_FILES[1].open("rb") as file:
        archive, digest = train.read_archive(file)
        with archive, np.load(source / BACKBONE / "artifacts/predictions.npz", allow_pickle=False) as predictions:
            if digest != plan["data_sha256"]:
                raise ValueError("当前 EEG 与主干训练数据指纹不同")
            train.check_archive(archive, plan["window_samples"])
            manifest = dict(seed=SEED, settings=SIGNED_SETTINGS if args.signed else SETTINGS, data_sha256=digest,
                            source_run=str(source.relative_to(data.PROJECT_DIR)), source_plan=plan,
                            torch_version=str(torch.__version__))
            if not args.signed:
                manifest.update(source_blocks=[[1, 3, 5], [2, 4, 6]], mispair="roll_source_by_one")
            manifest["protocol"] = "loso_fixed_window"
            train.save_manifest(artifacts / "run.json", manifest)
            evaluate_windows(archive, plan, predictions, output, args.signed)


if __name__ == "__main__":
    main()
