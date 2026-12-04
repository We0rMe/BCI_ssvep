"""预处理 1 固定窗，独立运行 MTSNet 的源域泛化对照。"""

import argparse
from pathlib import Path

from configs import config
from . import config as mtsnet_dg_config
from data_preprocess import config as data_config
from evaluate import evaluate_experiment
from smoke_test.check_gpu import probe_dataset
from train import train_experiment


def main():
    arms = ("ce", "adversarial", "prototype", "prototype_shuffled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--objectives", choices=arms, nargs="+", default=arms)
    parser.add_argument("--run-dir", type=Path, help="覆盖各组训练或预检的输出根目录")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--evaluate-only", action="store_true")
    mode.add_argument("--preflight", action="store_true", help="用各组的实际损失做首折 GPU 预检")
    args = parser.parse_args()
    if len(set(args.objectives)) != len(args.objectives):
        parser.error("--objectives 不能重复")

    source = data_config.OUTPUT_FILES[1]
    root = data_config.PROJECT_DIR / ("smoke_test/output" if args.preflight else "results")
    run_dir = args.run_dir or root / "mtsnet_dg" / f"seed{mtsnet_dg_config.SEED}"
    original = mtsnet_dg_config.SETTINGS
    window_mode = config.WINDOW_MODE
    try:
        config.WINDOW_MODE = "fixed"
        for arm in args.objectives:
            shuffled = arm == "prototype_shuffled"
            mtsnet_dg_config.SETTINGS = dict(original, objective="prototype" if shuffled else arm,
                                             shuffle_prototype_groups=shuffled)
            folder = run_dir / arm
            if args.preflight:
                probe_dataset(("mtsnet_dg",), 1, source, folder / "preflight")
                continue
            if not args.evaluate_only:
                train_experiment(source, folder, ("mtsnet_dg",), preprocess_id=1)
            evaluate_experiment(source, folder, preprocess_id=1)
    finally:
        mtsnet_dg_config.SETTINGS = original
        config.WINDOW_MODE = window_mode


if __name__ == "__main__":
    main()
