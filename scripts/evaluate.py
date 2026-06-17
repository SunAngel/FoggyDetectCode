"""Evaluate FoggyDetect model across fog density levels."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.evaluation.evaluator import FogEvaluator
from src.utils.logging_utils import setup_logging


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate FoggyDetect across fog levels")
    p.add_argument("--config", default="configs/eval.yaml", help="Eval config YAML")
    p.add_argument("--data", default=None, help="Override dataset YAML path")
    p.add_argument("--images", nargs="*", default=None, help="Image paths for offline evaluation")
    p.add_argument("--log-dir", default=None, help="Log directory")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    log = setup_logging(log_dir=args.log_dir, name="foggydetect.evaluate")

    config_path = Path(args.config)
    if not config_path.exists():
        log.error("Config not found: %s", config_path)
        sys.exit(1)

    evaluator = FogEvaluator(str(config_path))

    if args.images:
        log.info("Running offline evaluation on %d images", len(args.images))
        results = evaluator.evaluate_on_foggy_images(args.images)
    else:
        log.info("Running dataset evaluation")
        results = evaluator.run(data_yaml=args.data)

    print("\n── Evaluation Summary ──")
    for level, metrics in results.items():
        print(f"  {level}: {metrics}")

    print("\nNext step: python app.py  (start the web demo)")


if __name__ == "__main__":
    main()
