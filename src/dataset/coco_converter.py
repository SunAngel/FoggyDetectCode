"""Convert COCO and Open Images annotations to YOLO format for animal classes.

Class mapping used across FoggyDetect (unified 8-class scheme):
    0: Car          - KITTI
    1: Pedestrian   - KITTI
    2: Cyclist      - KITTI
    3: Van          - KITTI
    4: Truck        - KITTI
    5: Cat          - COCO category_id=17
    6: Dog          - COCO category_id=18
    7: Deer         - Open Images label=/m/09kx5  (or custom)

Sources:
    Cat + Dog  → COCO 2017  https://cocodataset.org/#download
    Deer       → Open Images v7  https://storage.googleapis.com/openimages/web/download_v7.html
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ── COCO category IDs for the animal classes we want ─────────────────────────
COCO_ANIMAL_MAP: Dict[int, int] = {
    17: 5,   # cat   → FoggyDetect class 5
    18: 6,   # dog   → FoggyDetect class 6
}

# Open Images class label for Deer (MID = /m/09kx5)
OPEN_IMAGES_DEER_MID = "/m/09kx5"
DEER_CLASS_ID = 7


def convert_coco_to_yolo(
    annotations_json: str,
    image_dir: str,
    output_label_dir: str,
    coco_id_map: Optional[Dict[int, int]] = None,
    min_box_area: float = 100.0,
) -> Tuple[int, int]:
    """Convert COCO JSON annotations to YOLO-format .txt label files.

    Parameters
    ----------
    annotations_json  : path to COCO instances_*.json
    image_dir         : directory containing the COCO images
    output_label_dir  : where YOLO .txt files are written
    coco_id_map       : {coco_category_id: foggydetect_class_id}
                        defaults to COCO_ANIMAL_MAP (cat + dog only)
    min_box_area      : skip boxes with pixel area below this value

    Returns
    -------
    (converted_images, skipped_images)
    """
    if coco_id_map is None:
        coco_id_map = COCO_ANIMAL_MAP

    with open(annotations_json, "r") as f:
        coco = json.load(f)

    # Build lookup: image_id -> {filename, width, height}
    images: Dict[int, dict] = {}
    for img in coco["images"]:
        images[img["id"]] = {
            "file_name": img["file_name"],
            "width": img["width"],
            "height": img["height"],
        }

    # Build lookup: image_id -> list of YOLO annotation strings
    yolo_labels: Dict[int, List[str]] = {img_id: [] for img_id in images}

    for ann in coco["annotations"]:
        cat_id = ann["category_id"]
        if cat_id not in coco_id_map:
            continue
        cls_id = coco_id_map[cat_id]
        img_info = images.get(ann["image_id"])
        if img_info is None:
            continue

        W, H = img_info["width"], img_info["height"]
        x, y, w, h = ann["bbox"]  # COCO format: [x_min, y_min, width, height]

        if w * h < min_box_area:
            continue

        cx = (x + w / 2.0) / W
        cy = (y + h / 2.0) / H
        nw = w / W
        nh = h / H

        cx = max(0.0, min(1.0, cx))
        cy = max(0.0, min(1.0, cy))
        nw = max(0.0, min(1.0, nw))
        nh = max(0.0, min(1.0, nh))

        yolo_labels[ann["image_id"]].append(
            f"{cls_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"
        )

    out_dir = Path(output_label_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = Path(image_dir)

    converted = 0
    skipped = 0

    for img_id, anns in yolo_labels.items():
        if not anns:
            continue  # image has no relevant annotations
        img_info = images[img_id]
        stem = Path(img_info["file_name"]).stem

        # Only write label if image actually exists
        found = any((img_dir / img_info["file_name"]).exists()
                    for _ in [img_dir / img_info["file_name"]])
        if not found:
            skipped += 1
            continue

        out_path = out_dir / f"{stem}.txt"
        with open(out_path, "w") as f:
            f.write("\n".join(anns) + "\n")
        converted += 1

    return converted, skipped


def convert_openimages_deer_to_yolo(
    bbox_csv: str,
    class_desc_csv: str,
    image_dir: str,
    output_label_dir: str,
    min_box_area: float = 100.0,
) -> Tuple[int, int]:
    """Convert Open Images bounding-box CSV to YOLO labels for Deer only.

    Parameters
    ----------
    bbox_csv        : path to Open Images train-annotations-bbox.csv
    class_desc_csv  : path to oidv7-class-descriptions.csv (for MID lookup)
    image_dir       : directory containing Open Images images
    output_label_dir: where YOLO .txt files are written

    Returns
    -------
    (converted_images, skipped_images)
    """
    import csv

    out_dir = Path(output_label_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = Path(image_dir)

    # Read CSV header to find column indices
    converted = 0
    skipped = 0

    # Accumulate per-image annotations
    per_image: Dict[str, List[str]] = {}

    with open(bbox_csv, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("LabelName", "") != OPEN_IMAGES_DEER_MID:
                continue
            img_id = row["ImageID"]
            # Open Images boxes are already normalised [0,1]
            x1 = float(row["XMin"])
            x2 = float(row["XMax"])
            y1 = float(row["YMin"])
            y2 = float(row["YMax"])
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            nw = x2 - x1
            nh = y2 - y1
            if nw * nh * 1e6 < min_box_area:  # approximate pixel area check
                continue
            per_image.setdefault(img_id, []).append(
                f"{DEER_CLASS_ID} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"
            )

    for img_id, anns in per_image.items():
        # Images can be .jpg
        img_found = (img_dir / f"{img_id}.jpg").exists()
        if not img_found:
            skipped += 1
            continue
        out_path = out_dir / f"{img_id}.txt"
        with open(out_path, "w") as f:
            f.write("\n".join(anns) + "\n")
        converted += 1

    return converted, skipped


def merge_label_dirs(
    label_dirs: List[str],
    output_dir: str,
) -> int:
    """Merge multiple YOLO label directories into one output directory.

    If the same filename exists in multiple dirs, their annotations are
    concatenated (union of all boxes).

    Returns total number of label files written.
    """
    from collections import defaultdict

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_lines: Dict[str, List[str]] = defaultdict(list)

    for ldir in label_dirs:
        for lf in Path(ldir).glob("*.txt"):
            with open(lf) as f:
                lines = [l.strip() for l in f if l.strip()]
            all_lines[lf.name].extend(lines)

    count = 0
    for fname, lines in all_lines.items():
        with open(out_dir / fname, "w") as f:
            f.write("\n".join(lines) + "\n")
        count += 1
    return count
