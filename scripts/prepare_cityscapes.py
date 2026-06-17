"""Prepare the Foggy Cityscapes image-only dataset for FoggyDetect training.

Since this dataset ships with no bounding-box labels, this script uses a
pretrained YOLOv8m model (COCO) to auto-label the No_Fog images, then maps
COCO class IDs to the 5 FoggyDetect classes:
    0 Car        ← COCO car(2)
    1 Pedestrian ← COCO person(0)
    2 Cyclist    ← COCO bicycle(1) / motorcycle(3)
    3 Van        ← COCO truck(7) [small trucks treated as vans]
    4 Truck      ← COCO truck(7) [large trucks]

Usage:
    python3 scripts/prepare_cityscapes.py \
        --src  data/raw/foggy_cityscapes/Foggy_Cityscapes \
        --out  data/raw \
        --conf 0.35
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.utils.logging_utils import setup_logging

# COCO class ID → FoggyDetect class ID
# None = skip (not in our 5-class set)
COCO_TO_FOGGY: dict[int, int | None] = {
    0:  1,   # person     → Pedestrian
    1:  2,   # bicycle    → Cyclist
    2:  0,   # car        → Car
    3:  2,   # motorcycle → Cyclist
    5:  4,   # bus        → Truck
    7:  4,   # truck      → Truck
    9:  3,   # traffic light → skip (set None to exclude)
}
# Re-map: large box area → Van (3), small → Truck (4) is hard without depth.
# Simplification: COCO truck(7) → class 4 Truck always.


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare Foggy Cityscapes → YOLO labels")
    p.add_argument(
        "--src",
        default="data/raw/foggy_cityscapes/Foggy_Cityscapes",
        help="Path containing No_Fog/, Dense_Fog/, Medium_Fog/ subdirectories",
    )
    p.add_argument(
        "--out",
        default="data/raw",
        help="Output root; images→ out/images/, labels→ out/labels/",
    )
    p.add_argument(
        "--conf",
        type=float,
        default=0.35,
        help="YOLO confidence threshold for pseudo-labeling (default 0.35)",
    )
    p.add_argument(
        "--fog-subsets",
        nargs="+",
        default=["No_Fog"],
        help="Which subsets to auto-label (default: No_Fog only)",
    )
    p.add_argument(
        "--weights",
        default="yolov8m.pt",
        help="Pretrained YOLO weights for pseudo-labeling (default: yolov8m.pt)",
    )
    p.add_argument(
        "--min-area",
        type=float,
        default=400.0,
        help="Minimum bounding box pixel area to keep (default 400)",
    )
    return p.parse_args()


def _yolo_box(x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> str:
    """Convert xyxy pixel coords → YOLO normalized cx cy w h string."""
    cx = (x1 + x2) / 2 / w
    cy = (y1 + y2) / 2 / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    return f"{cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def auto_label(
    image_paths: list[Path],
    out_label_dir: Path,
    weights: str,
    conf: float,
    min_area: float,
    log: logging.Logger,
) -> tuple[int, int]:
    """Run pretrained YOLO on images and write YOLO-format pseudo-labels.

    Returns (labeled_count, skipped_count).
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        log.error("ultralytics not installed. Run: pip install ultralytics")
        sys.exit(1)

    log.info("Loading pretrained model: %s", weights)
    model = YOLO(weights)

    labeled = skipped = 0
    total = len(image_paths)

    for idx, img_path in enumerate(image_paths, 1):
        if idx % 50 == 0 or idx == total:
            log.info("  Auto-labeling %d/%d ...", idx, total)

        results = model.predict(str(img_path), conf=conf, verbose=False)
        r = results[0]

        lines: list[str] = []
        if r.boxes is not None:
            orig_h, orig_w = r.orig_shape
            for box in r.boxes:
                coco_cls = int(box.cls[0])
                foggy_cls = COCO_TO_FOGGY.get(coco_cls)
                if foggy_cls is None:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                area = (x2 - x1) * (y2 - y1)
                if area < min_area:
                    continue
                coords = _yolo_box(x1, y1, x2, y2, orig_w, orig_h)
                lines.append(f"{foggy_cls} {coords}")

        label_path = out_label_dir / (img_path.stem + ".txt")
        label_path.write_text("\n".join(lines))

        if lines:
            labeled += 1
        else:
            skipped += 1

    return labeled, skipped


def main() -> None:
    args = parse_args()
    log = setup_logging(name="foggydetect.prepare_cityscapes")

    src = Path(args.src)
    out = Path(args.out)

    if not src.exists():
        log.error(
            "Source not found: %s\n"
            "Extract foggy_cityspace.zip first:\n"
            "  unzip ~/Downloads/foggy_cityspace.zip -d data/raw/foggy_cityscapes/",
            src,
        )
        sys.exit(1)

    out_img_dir = out / "images"
    out_lbl_dir = out / "labels"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    # Collect images from requested subsets
    image_paths: list[Path] = []
    for subset in args.fog_subsets:
        subset_dir = src / subset
        if not subset_dir.exists():
            log.warning("Subset not found, skipping: %s", subset_dir)
            continue
        imgs = sorted(subset_dir.glob("*.png")) + sorted(subset_dir.glob("*.jpg"))
        log.info("Found %d images in %s", len(imgs), subset)
        image_paths.extend(imgs)

    if not image_paths:
        log.error("No images found in %s under subsets %s", src, args.fog_subsets)
        sys.exit(1)

    log.info("Total images to process: %d", len(image_paths))

    # Copy images to out/images/  (prefix with 'cs_' to avoid name collisions with KITTI)
    log.info("Copying images → %s", out_img_dir)
    copied = 0
    for img_path in image_paths:
        dest = out_img_dir / f"cs_{img_path.name}"
        if not dest.exists():
            shutil.copy2(img_path, dest)
            copied += 1
    log.info("Copied %d images (prefix: cs_)", copied)

    # Auto-label with pretrained YOLO
    log.info("Auto-labeling with %s (conf=%.2f) ...", args.weights, args.conf)
    dest_paths = [out_img_dir / f"cs_{p.name}" for p in image_paths]
    labeled, skipped = auto_label(
        dest_paths, out_lbl_dir, args.weights, args.conf, args.min_area, log
    )

    log.info(
        "Done. %d/%d images got labels, %d had no detections (empty label files kept).",
        labeled,
        len(image_paths),
        skipped,
    )
    print(
        f"\nNext step: python3 scripts/synthesize_fog.py"
        f" --input {out}/images"
        f" --labels {out}/labels"
        f" --output data/foggy"
        f" --betas 0.1 0.3 0.5 1.0 1.5 2.5"
    )


if __name__ == "__main__":
    main()
