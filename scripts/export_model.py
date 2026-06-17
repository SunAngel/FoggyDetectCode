"""Export a trained YOLOv8 model to ONNX or TensorRT."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.models.yolo_wrapper import FoggyYOLO
from src.utils.logging_utils import setup_logging


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export FoggyDetect model")
    p.add_argument("--weights", required=True, help="Path to .pt weights file")
    p.add_argument(
        "--format", default="onnx",
        choices=["onnx", "torchscript", "tflite", "engine"],
        help="Export format"
    )
    p.add_argument("--output", default="outputs/onnx/", help="Output directory")
    p.add_argument("--device", default="", help="Device (cpu/0/mps)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    log = setup_logging(name="foggydetect.export")

    weights_path = Path(args.weights)
    if not weights_path.exists():
        log.error("Weights not found: %s", weights_path)
        sys.exit(1)

    log.info("Loading model from %s", weights_path)
    model = FoggyYOLO(weights=str(weights_path), device=args.device)

    log.info("Exporting to format: %s", args.format)
    exported = model.export(format=args.format, output_dir=args.output)
    log.info("Exported to: %s", exported)

    print(f"\nNext step: python scripts/hf_workflow.py --upload --weights {weights_path} --onnx {exported}")


if __name__ == "__main__":
    main()
