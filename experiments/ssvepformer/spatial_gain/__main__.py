"""固定窗预处理 1。种子 42 补增益对照，新种子配对训练普通版、增益版和完整版。"""

import argparse
from pathlib import Path

from configs import config
from data_preprocess import config as data
from evaluate import evaluate_experiment
from smoke_test.check_gpu import probe_dataset
from train import train_experiment


MODELS = ("ssvepformer", "ssvepformer_gain", "ssvepformer_spatial")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42],
                        help="默认仅用种子 42 补 Gain 对照，指定其他种子时配对训练三组")
    parser.add_argument("--run-dir", type=Path, default=data.PROJECT_DIR / "results/ssvepformer_spatial_controls")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--preflight", action="store_true", help="检查三种模型的 CUDA 前后向")
    group.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 for seed in args.seeds):
        parser.error("种子须为不重复的非负整数")
    previous = config.SEED, config.WINDOW_MODE
    source = data.OUTPUT_FILES[1]
    try:
        config.WINDOW_MODE = "fixed"
        if args.preflight:
            config.SEED = args.seeds[0]
            probe_dataset(MODELS, 1, source, args.run_dir / "preflight")
            return
        for seed in args.seeds:
            config.SEED = seed
            names = ("ssvepformer_gain",) if seed == 42 else MODELS
            folder = args.run_dir / f"seed{seed}"
            if not args.evaluate_only:
                train_experiment(source, folder, names, preprocess_id=1)
            evaluate_experiment(source, folder, preprocess_id=1)
    finally:
        config.SEED, config.WINDOW_MODE = previous


if __name__ == "__main__":
    main()
