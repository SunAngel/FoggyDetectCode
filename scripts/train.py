"""Train FoggyDetect model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.training.trainer import FoggyDetectTrainer
from src.utils.logging_utils import setup_logging


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train FoggyDetect YOLOv8 model")
    p.add_argument(
        "--config", default="configs/train.yaml",
        help="Training config YAML path"
    )
    p.add_argument(
        "--epochs", type=int, default=None,
        help="Override epochs in config"
    )
    p.add_argument(
        "--resume", default=None,
        help="Resume from checkpoint path (e.g. outputs/kitti_v1/weights/last.pt)"
    )
    p.add_argument(
        "--log-dir", default=None,
        help="Optional directory to save log file"
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    log = setup_logging(log_dir=args.log_dir, name="foggydetect.train")

    config_path = Path(args.config)
    if not config_path.exists():
        log.error("Config not found: %s", config_path)
        sys.exit(1)

    trainer = FoggyDetectTrainer(str(config_path))

    if args.epochs is not None:
        trainer.cfg.setdefault("training", {})["epochs"] = args.epochs
        log.info("Overriding epochs → %d", args.epochs)

    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.exists():
            log.error("Resume checkpoint not found: %s", resume_path)
            sys.exit(1)
        log.info("Resuming from checkpoint: %s", resume_path)
        trainer.cfg.setdefault("training", {})["resume"] = str(resume_path)

    log.info("Starting FoggyDetect training with config: %s", config_path)
    results = trainer.run()

    log.info("Training complete.")
    print("\nNext step: python scripts/evaluate.py --config configs/eval.yaml")


if __name__ == "__main__":
    main()
