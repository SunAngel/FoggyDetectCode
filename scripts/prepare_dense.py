"""prepare_dense.py — Convert DENSE / STF Austria fog dataset to YOLO format.

Dataset: "Seeing Through Fog Without Seeing Fog" (STF / DENSE)
Paper  : Heinzler et al., CVPR 2020
Zenodo : https://zenodo.org/record/6519750  (STF_dataset.zip, ~7 GB)
License: CC BY 4.0

Why DENSE matters
-----------------
Unlike KITTI (clear-weather + synthetic fog), DENSE contains REAL fog images
captured in Austria under genuine Alpine fog conditions at:
  - 0 m visibility  (dense / black fog)
  - 30 m visibility (very dense fog)
  - 75 m visibility (dense fog)
  - 150 m visibility (moderate fog)
  - 300 m visibility (light fog)
  - clear conditions

This makes it the best real-world evaluation set for any fog-robust detector.

DENSE annotation format (per .csv row)
---------------------------------------
  frame_id, class_id, class_name, truncated, occluded, alpha,
  x1, y1, x2, y2,          ← pixel bbox (left top right bottom)
  h3d, w3d, l3d,            ← 3-D size (ignored here)
  x3d, y3d, z3d, rot_y     ← 3-D pose (ignored here)

Class mapping (DENSE → FoggyDetect 8-class)
--------------------------------------------
  DENSE "Car"         → cls 0
  DENSE "Pedestrian"  → cls 1
  DENSE "Bicycle"     → cls 2  (mapped to Cyclist)
  DENSE "Truck"       → cls 4
  (Bus, Motorcycle, Misc → skipped)

Usage
-----
  python scripts/prepare_dense.py \\
      --src  ~/Downloads/STF_dataset/stf \\
      --out  data/dense \\
      [--splits train val test] \\
      [--min-area 400]
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

# ── Class mapping ─────────────────────────────────────────────────────────────
# FoggyDetect 8-class scheme:
#   0=Car  1=Pedestrian  2=Cyclist  3=Van  4=Truck  5=Cat  6=Dog  7=Deer
DENSE_CLASS_MAP = {
    "Car":          0,
    "car":          0,
    "Pedestrian":   1,
    "pedestrian":   1,
    "Person":       1,
    "person":       1,
    "Bicycle":      2,
    "bicycle":      2,
    "Cyclist":      2,
    "cyclist":      2,
    "Van":          3,
    "van":          3,
    "Truck":        4,
    "truck":        4,
}
SKIP_CLASSES = {"Bus", "bus", "Motorcycle", "motorcycle", "Misc", "misc",
                "DontCare", "dontcare", "Tram", "tram"}

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

# Fog-level labels for STF split naming
VISIBILITY_LABELS = {
    "clear":           "clear",
    "0":               "dense_fog_0m",
    "30":              "dense_fog_30m",
    "75":              "dense_fog_75m",
    "150":             "moderate_fog_150m",
    "300":             "light_fog_300m",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Convert DENSE/STF Austria fog dataset to YOLO format",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--src", required=True,
                   help="Path to STF root directory (contains train/ val/ test/)")
    p.add_argument("--out", required=True,
                   help="Output directory")
    p.add_argument("--splits", nargs="+", default=["train", "val", "test"],
                   help="Which splits to process (default: train val test)")
    p.add_argument("--min-area", type=float, default=400.0,
                   help="Minimum bounding box pixel area to include (default 400)")
    p.add_argument("--fog-only", action="store_true",
                   help="Only include foggy images (skip clear-weather split)")
    p.add_argument("--clear-only", action="store_true",
                   help="Only include clear-weather images")
    p.add_argument("--workers", type=int, default=4)
    return p.parse_args()


# ── Annotation parsers ────────────────────────────────────────────────────────

def _parse_dense_csv(csv_path: Path) -> list[dict]:
    """Parse DENSE .csv annotation file.

    Returns list of dicts with keys: class_name, x1, y1, x2, y2.
    """
    rows = []
    try:
        with open(csv_path, newline="") as f:
            reader = csv.reader(f)
            for row in reader:
                if not row or row[0].startswith("#"):
                    continue
                # Try to parse: class_name, truncated, occluded, alpha, x1, y1, x2, y2, ...
                # Some versions have an extra frame-id column
                try:
                    if len(row) >= 8:
                        # Find class column (first non-numeric string)
                        class_name = row[0].strip()
                        if class_name.lstrip("-").replace(".", "").isdigit():
                            # First column is frame id
                            class_name = row[1].strip()
                            x1, y1, x2, y2 = float(row[5]), float(row[6]), float(row[7]), float(row[8])
                        else:
                            x1, y1, x2, y2 = float(row[4]), float(row[5]), float(row[6]), float(row[7])
                        rows.append({"class_name": class_name, "x1": x1, "y1": y1, "x2": x2, "y2": y2})
                except (ValueError, IndexError):
                    continue
    except Exception:
        pass
    return rows


def _parse_dense_kitti_txt(txt_path: Path) -> list[dict]:
    """Parse DENSE KITTI-style .txt annotation (alternative format).

    Format per line: class truncated occluded alpha x1 y1 x2 y2 h w l X Y Z ry
    """
    rows = []
    try:
        for line in txt_path.read_text().strip().splitlines():
            parts = line.strip().split()
            if len(parts) < 8:
                continue
            class_name = parts[0]
            try:
                x1, y1, x2, y2 = float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])
                rows.append({"class_name": class_name, "x1": x1, "y1": y1, "x2": x2, "y2": y2})
            except ValueError:
                continue
    except Exception:
        pass
    return rows


def _bbox_to_yolo(x1, y1, x2, y2, W, H):
    """Convert pixel bbox (x1,y1,x2,y2) to normalised YOLO (cx,cy,w,h)."""
    cx = ((x1 + x2) / 2.0) / W
    cy = ((y1 + y2) / 2.0) / H
    w  = (x2 - x1) / W
    h  = (y2 - y1) / H
    return cx, cy, w, h


# ── Core converter ────────────────────────────────────────────────────────────

def convert_split(
    split_dir: Path,
    out_img_dir: Path,
    out_lbl_dir: Path,
    min_area: float,
    fog_only: bool,
    clear_only: bool,
) -> Counter:
    """Convert one split (train/val/test) from DENSE to YOLO format."""
    import cv2

    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    # Find image directory — DENSE stores images in camera/ or rgb/ or left/
    img_dir = None
    for candidate in ["camera", "rgb", "left", "images", "cam_stereo_left_lut"]:
        d = split_dir / candidate
        if d.exists():
            img_dir = d
            break
    if img_dir is None:
        # Try recursive search
        img_dirs = [p for p in split_dir.rglob("*") if p.is_dir()
                    and any(f.suffix.lower() in IMG_EXTS for f in p.iterdir() if f.is_file())]
        img_dir = img_dirs[0] if img_dirs else split_dir

    # Find label directory — gt/ or labels/ or label/
    lbl_dir = None
    for candidate in ["gt", "labels", "label", "annotations", "groundtruth"]:
        d = split_dir / candidate
        if d.exists():
            lbl_dir = d
            break

    images = sorted(p for p in img_dir.rglob("*") if p.suffix.lower() in IMG_EXTS)
    counts = Counter()

    for img_path in images:
        # Fog / clear filter
        path_str = str(img_path).lower()
        is_clear = "clear" in path_str or "no_fog" in path_str
        if fog_only and is_clear:
            continue
        if clear_only and not is_clear:
            continue

        # Read image to get dimensions
        img = cv2.imread(str(img_path))
        if img is None:
            counts["skip_unreadable"] += 1
            continue
        H, W = img.shape[:2]

        # Find matching annotation
        ann_rows = []
        if lbl_dir is not None:
            # Try CSV first
            csv_p = lbl_dir / f"{img_path.stem}.csv"
            if csv_p.exists():
                ann_rows = _parse_dense_csv(csv_p)
            else:
                # Try KITTI-style .txt
                txt_p = lbl_dir / f"{img_path.stem}.txt"
                if txt_p.exists():
                    ann_rows = _parse_dense_kitti_txt(txt_p)
                else:
                    # Try finding annotation in sibling dir relative to img
                    for gt_name in ["gt", "labels", "label"]:
                        alt_csv = img_path.parent.parent / gt_name / f"{img_path.stem}.csv"
                        alt_txt = img_path.parent.parent / gt_name / f"{img_path.stem}.txt"
                        if alt_csv.exists():
                            ann_rows = _parse_dense_csv(alt_csv)
                            break
                        if alt_txt.exists():
                            ann_rows = _parse_dense_kitti_txt(alt_txt)
                            break

        # Convert to YOLO
        yolo_lines = []
        for row in ann_rows:
            cls_name = row["class_name"]
            if cls_name in SKIP_CLASSES:
                counts[f"skip_{cls_name}"] += 1
                continue
            cls_id = DENSE_CLASS_MAP.get(cls_name)
            if cls_id is None:
                counts[f"unknown_{cls_name}"] += 1
                continue

            x1, y1, x2, y2 = row["x1"], row["y1"], row["x2"], row["y2"]
            area = (x2 - x1) * (y2 - y1)
            if area < min_area:
                counts["skip_small"] += 1
                continue

            cx, cy, w, h = _bbox_to_yolo(x1, y1, x2, y2, W, H)
            cx = max(0.0, min(1.0, cx))
            cy = max(0.0, min(1.0, cy))
            w  = max(0.0, min(1.0, w))
            h  = max(0.0, min(1.0, h))
            yolo_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            counts[f"cls_{cls_id}"] += 1

        # Write outputs
        dst_img = out_img_dir / img_path.name
        if not dst_img.exists():
            shutil.copy2(img_path, dst_img)

        dst_lbl = out_lbl_dir / f"{img_path.stem}.txt"
        dst_lbl.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""))
        counts["images_ok"] += 1

    return counts


# ── dataset.yaml writer ───────────────────────────────────────────────────────

def write_dataset_yaml(out_root: Path, has_train: bool, has_val: bool) -> None:
    try:
        import yaml
    except ImportError:
        print("  WARNING: pyyaml not installed — skipping dataset.yaml")
        return

    class_names = ["Car", "Pedestrian", "Cyclist", "Van", "Truck",
                   "Cat", "Dog", "Deer"]
    data = {
        "path": str(out_root.resolve()),
        "nc":   8,
        "names": class_names,
    }
    if has_train:
        data["train"] = "train/images"
    if has_val:
        data["val"] = "val/images"
    else:
        data["val"] = "test/images"
    data["test"] = "test/images"

    yaml_path = out_root / "dense_dataset.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)
    print(f"  dense_dataset.yaml → {yaml_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    src  = Path(args.src)
    out  = Path(args.out)

    if not src.exists():
        print(f"ERROR: STF source directory not found: {src}")
        print("\nDownload DENSE dataset first:")
        print("  curl -L 'https://zenodo.org/record/6519750/files/STF_dataset.zip'")
        print("       -o ~/Downloads/STF_dataset.zip")
        print("  unzip ~/Downloads/STF_dataset.zip -d ~/Downloads/")
        print(f"\n  Then re-run with: --src ~/Downloads/STF_dataset/stf --out {out}")
        sys.exit(1)

    CLASS_NAMES = {0: "Car", 1: "Pedestrian", 2: "Cyclist",
                   3: "Van", 4: "Truck", 5: "Cat", 6: "Dog", 7: "Deer"}

    print("\n" + "=" * 60)
    print("  DENSE / STF Austria Fog Dataset → YOLO")
    print("=" * 60)
    print(f"  Source  : {src}")
    print(f"  Output  : {out}")
    print(f"  Splits  : {args.splits}")
    print(f"  Min area: {args.min_area} px²")
    fog_filter = "fog-only" if args.fog_only else ("clear-only" if args.clear_only else "all")
    print(f"  Filter  : {fog_filter}")
    print("=" * 60 + "\n")

    total_counts: Counter = Counter()
    has_train = "train" in args.splits
    has_val   = "val"   in args.splits

    for split in args.splits:
        split_dir = src / split
        if not split_dir.exists():
            print(f"  WARNING: split '{split}' not found at {split_dir}, skipping")
            continue

        print(f"  Processing split: {split}/")
        counts = convert_split(
            split_dir,
            out_img_dir=out / split / "images",
            out_lbl_dir=out / split / "labels",
            min_area=args.min_area,
            fog_only=args.fog_only,
            clear_only=args.clear_only,
        )
        total_counts += counts

        ok = counts["images_ok"]
        print(f"    {ok} images converted")
        for cls_id, cls_name in CLASS_NAMES.items():
            n = counts.get(f"cls_{cls_id}", 0)
            if n:
                print(f"    cls {cls_id} {cls_name:<12}: {n:>6} boxes")
        if counts["skip_small"]:
            print(f"    Skipped (too small): {counts['skip_small']}")
        print()

    # Write dataset.yaml
    write_dataset_yaml(out, has_train, has_val)

    # Print summary
    print("=" * 60)
    print("  DENSE conversion complete")
    print("=" * 60)
    print(f"  Total images : {total_counts['images_ok']}")
    print(f"\n  Class distribution:")
    for cls_id, cls_name in CLASS_NAMES.items():
        n = total_counts.get(f"cls_{cls_id}", 0)
        bar = "█" * min(40, n // 200)
        print(f"    {cls_id} {cls_name:<12}: {n:>6}  {bar}")
    print(f"\n  Now merge with KITTI + animal labels:")
    print(f"    python scripts/make_fog_dataset.py \\")
    print(f"        --images {out}/train/images \\")
    print(f"        --labels {out}/train/labels \\")
    print(f"        --output data/dense_fog_synthetic \\")
    print(f"        --beta 0.1 0.3 0.5 1.0 1.5 2.5 --combined")
    print(f"\n  Or use DENSE directly as a real-fog validation set:")
    print(f"    yolo val model=best.pt data={out}/dense_dataset.yaml")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
