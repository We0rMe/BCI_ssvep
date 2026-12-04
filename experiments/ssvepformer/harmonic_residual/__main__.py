"""编号 1 固定窗下分别训练、评估幅度版和相位版谐波支路。"""

import argparse
from pathlib import Path

from configs import config
from . import config as ssvep_harmonic_config
from data_preprocess import config as data
from evaluate import evaluate_experiment
from train import train_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = ("amplitude", "phase")
    parser.add_argument("--modes", choices=modes, nargs="+", default=modes)
    parser.add_argument("--run-dir", type=Path, default=data.PROJECT_DIR / "results" / "ssvep_harmonic")
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    if len(args.modes) != len(set(args.modes)):
        parser.error("--modes 不能重复")

    old_window, old_settings = config.WINDOW_MODE, ssvep_harmonic_config.SETTINGS
    try:
        config.WINDOW_MODE = "fixed"
        for mode in args.modes:
            directory = args.run_dir / mode
            if not args.evaluate_only:
                ssvep_harmonic_config.SETTINGS = {**old_settings, "evidence_mode": mode}
                train_experiment(data.OUTPUT_FILES[1], directory, ("ssvep_harmonic",), preprocess_id=1)
            evaluate_experiment(data.OUTPUT_FILES[1], directory, preprocess_id=1)
    finally:
        config.WINDOW_MODE, ssvep_harmonic_config.SETTINGS = old_window, old_settings


if __name__ == "__main__":
    main()
