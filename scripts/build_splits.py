"""Build train/val/test splits from foggy dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.dataset.split_builder import build_splits
from src.utils.logging_utils import setup_logging


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build dataset splits")
    p.add_argument("--foggy", required=True, help="Foggy dataset root (contains beta_* dirs)")
    p.add_argument("--output", required=True, help="Output directory for split .txt files")
    p.add_argument("--clear", default=None, help="Optional clear image directory to add to training")
    p.add_argument(
        "--ratio", nargs=3, type=float, default=[0.8, 0.1, 0.1],
        metavar=("TRAIN", "VAL", "TEST"),
        help="Train/val/test split ratios (must sum to 1)"
    )
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    log = setup_logging(name="foggydetect.build_splits")

    ratio = tuple(args.ratio)
    if abs(sum(ratio) - 1.0) > 1e-4:
        log.error("Ratios must sum to 1.0, got %s", ratio)
        sys.exit(1)

    splits = build_splits(
        foggy_dir=args.foggy,
        splits_dir=args.output,
        ratio=ratio,
        seed=args.seed,
        include_clear=args.clear is not None,
        clear_image_dir=args.clear,
    )

    for split_name, paths in splits.items():
        log.info("  %s: %d images", split_name, len(paths))

    print(f"\nNext step: python scripts/train.py --config configs/train.yaml")


if __name__ == "__main__":
    main()
