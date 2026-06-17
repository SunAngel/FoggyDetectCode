"""Demo fog synthesis on a single image."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from src.fog.photorealistic_fog import PhotorealisticFogEngine
from src.utils.logging_utils import setup_logging


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Demo photorealistic fog on an image")
    p.add_argument("--image", required=True, help="Input image path")
    p.add_argument(
        "--beta", nargs="+", type=float,
        default=[0.1, 0.5, 1.0, 2.0, 4.0],
        help="Beta values to demonstrate"
    )
    p.add_argument("--output", default="outputs/demo/", help="Output directory")
    p.add_argument("--show", action="store_true", help="Display images (requires display)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    log = setup_logging(name="foggydetect.demo")

    img_path = Path(args.image)
    if not img_path.exists():
        log.error("Image not found: %s", img_path)
        sys.exit(1)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    img = cv2.imread(str(img_path))
    if img is None:
        log.error("Could not load image: %s", img_path)
        sys.exit(1)

    engine = PhotorealisticFogEngine()
    log.info("Synthesising fog at %d beta levels: %s", len(args.beta), args.beta)

    panels = [img.copy()]
    for beta in args.beta:
        foggy, meta = engine.synthesize(img, beta=beta)
        out_path = out_dir / f"{img_path.stem}_beta{beta:.1f}.jpg"
        cv2.imwrite(str(out_path), foggy)
        log.info(
            "β=%.2f | V=%.1f km | t_mean=%.3f | saved to %s",
            beta,
            meta["visibility_km"],
            meta["transmission_mean"],
            out_path,
        )
        panels.append(foggy)

    # Make a montage
    target_h = 360
    resized = []
    for p in panels:
        h, w = p.shape[:2]
        new_w = int(w * target_h / h)
        resized.append(cv2.resize(p, (new_w, target_h)))
    montage = np.hstack(resized)
    montage_path = out_dir / f"{img_path.stem}_montage.jpg"
    cv2.imwrite(str(montage_path), montage)
    log.info("Montage saved to %s", montage_path)

    if args.show:
        cv2.imshow("FoggyDetect Demo", montage)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    print(f"\nNext step: python app.py  (start the Flask demo server on :5000)")


if __name__ == "__main__":
    main()
