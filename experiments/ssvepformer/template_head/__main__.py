"""运行编号 1 固定窗上的 SSVEPMatch 对照。每个模式独立训练、续跑和评估。"""

import argparse
from pathlib import Path

from configs import config
from . import config as ssvep_match_config
from data_preprocess import config as data_config
from evaluate import evaluate_experiment
from train import train_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", choices=("A", "B", "C"), nargs="+", default=("A", "B", "C"))
    parser.add_argument("--run-dir", type=Path, default=data_config.PROJECT_DIR / "results" / "ssvep_match")
    parser.add_argument("--evaluate-only", action="store_true", help="只评估已完成训练的折")
    args = parser.parse_args()
    if len(set(args.modes)) != len(args.modes):
        parser.error("--modes 不能重复")

    # 仅覆盖本次命令进程的设置，共用配置文件可继续用于其他实验。
    config.WINDOW_MODE = "fixed"
    for mode in args.modes:
        directory = args.run_dir / mode
        if not args.evaluate_only:
            ssvep_match_config.SETTINGS = {**ssvep_match_config.SETTINGS, "template_mode": mode}
            train_experiment(data_config.OUTPUT_FILES[1], directory, ("ssvep_match",), preprocess_id=1)
        evaluate_experiment(data_config.OUTPUT_FILES[1], directory, preprocess_id=1)


if __name__ == "__main__":
    main()
