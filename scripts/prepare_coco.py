"""Prepare COCO (Cat/Dog) and Open Images (Deer) animal data for FoggyDetect.

This script downloads nothing automatically. It expects you to have already
downloaded the data from the official sources and tells you exactly where to
put each file.

Usage examples
--------------
# Step 1 – convert COCO cat + dog labels
python scripts/prepare_coco.py coco \
    --annotations /path/to/coco/annotations/instances_train2017.json \
    --images      /path/to/coco/train2017/ \
    --out-labels  data/raw/labels_animals/ \
    --out-images  data/raw/images/

# Step 2 – convert Open Images deer labels
python scripts/prepare_coco.py openimages \
    --bbox-csv   /path/to/oi/train-annotations-bbox.csv \
    --class-csv  /path/to/oi/oidv7-class-descriptions.csv \
    --images     /path/to/oi/train/ \
    --out-labels data/raw/labels_animals/ \
    --out-images data/raw/images/

# Step 3 – merge animal labels with existing KITTI labels
python scripts/prepare_coco.py merge \
    --dirs data/raw/labels/ data/raw/labels_animals/ \
    --out  data/raw/labels_merged/

Download instructions
---------------------
COCO 2017 (Cat + Dog):
  https://cocodataset.org/#download
  -> "2017 Train images [118K/18GB]"      -> extract to /path/to/coco/train2017/
  -> "2017 Train/Val annotations [241MB]" -> extract, use instances_train2017.json

Open Images v7 (Deer):
  https://storage.googleapis.com/openimages/web/download_v7.html
  -> Bounding boxes  : train-annotations-bbox.csv   (~4 GB)
  -> Class names     : oidv7-class-descriptions.csv (~1 MB)
  -> Images (Deer subset only – use fiftyone or aws s3):
       pip install fiftyone
       python -c "
         import fiftyone.zoo as foz
         ds = foz.load_zoo_dataset('open-images-v7', split='train',
                label_types=['detections'], classes=['Deer'], max_samples=3000)
         ds.export('/path/to/oi/train/', dataset_type=foz.types.ImageDirectory)
       "
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.dataset.coco_converter import (
    convert_coco_to_yolo,
    convert_openimages_deer_to_yolo,
    merge_label_dirs,
)
from src.utils.logging_utils import setup_logging


# ── Sub-command: coco ─────────────────────────────────────────────────────────

def cmd_coco(args: argparse.Namespace, log) -> None:
    ann = Path(args.annotations)
    img_dir = Path(args.images)
    out_labels = Path(args.out_labels)
    out_images = Path(args.out_images) if args.out_images else None

    if not ann.exists():
        log.error("Annotations JSON not found: %s", ann)
        print_coco_instructions()
        sys.exit(1)
    if not img_dir.exists():
        log.error("Image directory not found: %s", img_dir)
        sys.exit(1)

    log.info("Converting COCO cat + dog labels ...")
    converted, skipped = convert_coco_to_yolo(
        str(ann), str(img_dir), str(out_labels),
        min_box_area=args.min_area,
    )
    log.info("Converted %d images (%d skipped)", converted, skipped)

    # Optionally symlink images into out_images
    if out_images is not None:
        out_images.mkdir(parents=True, exist_ok=True)
        extensions = {".jpg", ".jpeg", ".png"}
        linked = 0
        for p in sorted(img_dir.iterdir()):
            if p.suffix.lower() not in extensions:
                continue
            link = out_images / p.name
            if not link.exists():
                link.symlink_to(p.resolve())
                linked += 1
        log.info("Symlinked %d images -> %s", linked, out_images)

    print(f"\nNext step: python scripts/prepare_coco.py merge "
          f"--dirs data/raw/labels/ {args.out_labels} --out data/raw/labels_merged/")


# ── Sub-command: openimages ───────────────────────────────────────────────────

def cmd_openimages(args: argparse.Namespace, log) -> None:
    bbox_csv = Path(args.bbox_csv)
    class_csv = Path(args.class_csv)
    img_dir = Path(args.images)
    out_labels = Path(args.out_labels)
    out_images = Path(args.out_images) if args.out_images else None

    if not bbox_csv.exists():
        log.error("BBox CSV not found: %s", bbox_csv)
        print_oi_instructions()
        sys.exit(1)

    log.info("Converting Open Images Deer labels ...")
    converted, skipped = convert_openimages_deer_to_yolo(
        str(bbox_csv), str(class_csv), str(img_dir), str(out_labels),
        min_box_area=args.min_area,
    )
    log.info("Converted %d images (%d skipped)", converted, skipped)

    if out_images is not None and img_dir.exists():
        out_images.mkdir(parents=True, exist_ok=True)
        linked = 0
        for p in sorted(img_dir.glob("*.jpg")):
            link = out_images / p.name
            if not link.exists():
                link.symlink_to(p.resolve())
                linked += 1
        log.info("Symlinked %d Deer images -> %s", linked, out_images)

    print(f"\nNext step: python scripts/prepare_coco.py merge "
          f"--dirs data/raw/labels/ {args.out_labels} --out data/raw/labels_merged/")


# ── Sub-command: merge ────────────────────────────────────────────────────────

def cmd_merge(args: argparse.Namespace, log) -> None:
    dirs = args.dirs
    out = args.out
    log.info("Merging %d label directories -> %s", len(dirs), out)
    count = merge_label_dirs(dirs, out)
    log.info("Wrote %d merged label files", count)
    print(f"\nNext step: python scripts/synthesize_fog.py "
          f"--input data/raw/images/ --labels {out} --output data/foggy/")


# ── Argument parsing ──────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Prepare COCO/Open Images animal data for FoggyDetect",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = p.add_subparsers(dest="command", required=True)

    # coco
    pc = sub.add_parser("coco", help="Convert COCO cat + dog labels")
    pc.add_argument("--annotations", required=True, help="Path to instances_train2017.json")
    pc.add_argument("--images", required=True, help="COCO image directory")
    pc.add_argument("--out-labels", required=True, help="Output YOLO label directory")
    pc.add_argument("--out-images", default=None, help="Symlink images here (optional)")
    pc.add_argument("--min-area", type=float, default=100.0, help="Min box area (px²)")

    # openimages
    poi = sub.add_parser("openimages", help="Convert Open Images Deer labels")
    poi.add_argument("--bbox-csv", required=True, help="train-annotations-bbox.csv")
    poi.add_argument("--class-csv", required=True, help="oidv7-class-descriptions.csv")
    poi.add_argument("--images", required=True, help="Open Images image directory")
    poi.add_argument("--out-labels", required=True, help="Output YOLO label directory")
    poi.add_argument("--out-images", default=None, help="Symlink images here (optional)")
    poi.add_argument("--min-area", type=float, default=100.0)

    # merge
    pm = sub.add_parser("merge", help="Merge multiple YOLO label dirs")
    pm.add_argument("--dirs", nargs="+", required=True, help="Label directories to merge")
    pm.add_argument("--out", required=True, help="Output merged label directory")

    return p


def print_coco_instructions() -> None:
    print("\n── COCO Download Instructions ──────────────────────────────────")
    print("  1. Go to https://cocodataset.org/#download")
    print("  2. Download '2017 Train images [118K/18GB]'")
    print("     -> unzip to: <your_path>/coco/train2017/")
    print("  3. Download '2017 Train/Val annotations [241MB]'")
    print("     -> unzip to: <your_path>/coco/annotations/")
    print("     -> you need: instances_train2017.json")
    print("  Then re-run with --annotations and --images set correctly.")


def print_oi_instructions() -> None:
    print("\n── Open Images Download Instructions (Deer) ────────────────────")
    print("  Option A – FiftyOne (easiest, downloads only Deer images):")
    print("    pip install fiftyone")
    print("    python -c \"")
    print("      import fiftyone.zoo as foz")
    print("      ds = foz.load_zoo_dataset('open-images-v7', split='train',")
    print("             label_types=['detections'], classes=['Deer'],")
    print("             max_samples=3000)")
    print("      ds.export('/path/to/oi/', dataset_type=foz.types.ImageDirectory)")
    print("    \"")
    print("  Option B – Manual:")
    print("  1. https://storage.googleapis.com/openimages/web/download_v7.html")
    print("  2. Download train-annotations-bbox.csv  (~4 GB)")
    print("  3. Download oidv7-class-descriptions.csv (~1 MB)")
    print("  4. Download Deer images via AWS S3 (Deer MID = /m/09kx5)")


def main() -> None:
    args = build_parser().parse_args()
    log = setup_logging(name="foggydetect.prepare_coco")

    if args.command == "coco":
        cmd_coco(args, log)
    elif args.command == "openimages":
        cmd_openimages(args, log)
    elif args.command == "merge":
        cmd_merge(args, log)


if __name__ == "__main__":
    main()
