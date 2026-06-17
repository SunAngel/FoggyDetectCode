"""Convert KITTI object detection labels to YOLO format.

Class ID scheme (shared across KITTI + COCO animal sources):
    0: Car          (KITTI)
    1: Pedestrian   (KITTI)
    2: Cyclist      (KITTI)
    3: Van          (KITTI)
    4: Truck        (KITTI)
    5: Cat          (COCO id 17)
    6: Dog          (COCO id 18)
    7: Deer         (Open Images / custom)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2

# Full project-wide class map (used by all converters)
ALL_CLASS_MAP: Dict[str, int] = {
    "Car": 0,
    "Pedestrian": 1,
    "Cyclist": 2,
    "Van": 3,
    "Truck": 4,
    "Cat": 5,
    "Dog": 6,
    "Deer": 7,
}

# KITTI-only subset (vehicle + people classes present in KITTI)
KITTI_CLASS_MAP: Dict[str, int] = {
    "Car": 0,
    "Pedestrian": 1,
    "Cyclist": 2,
    "Van": 3,
    "Truck": 4,
}

IGNORED_CLASSES = {"DontCare", "Misc", "Person_sitting", "Tram"}


def convert_kitti_to_yolo(
    kitti_label_dir: str,
    image_dir: str,
    output_label_dir: str,
    class_map: Optional[Dict[str, int]] = None,
    min_box_area: float = 100.0,
) -> Tuple[int, int]:
    """Convert KITTI .txt labels to YOLO format.

    Parameters
    ----------
    kitti_label_dir : directory containing KITTI .txt label files
    image_dir       : directory containing corresponding images
    output_label_dir: where YOLO .txt labels will be written
    class_map       : mapping class name -> integer id (default KITTI_CLASS_MAP)
    min_box_area    : boxes with pixel area below this are skipped

    Returns
    -------
    (converted_count, skipped_count)
    """
    if class_map is None:
        class_map = KITTI_CLASS_MAP

    label_dir = Path(kitti_label_dir)
    img_dir = Path(image_dir)
    out_dir = Path(output_label_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    converted = 0
    skipped = 0

    extensions = [".png", ".jpg", ".jpeg"]

    for label_file in sorted(label_dir.glob("*.txt")):
        stem = label_file.stem

        # Find corresponding image to get dimensions
        img_path = None
        for ext in extensions:
            candidate = img_dir / f"{stem}{ext}"
            if candidate.exists():
                img_path = candidate
                break
        if img_path is None:
            skipped += 1
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            skipped += 1
            continue
        H, W = img.shape[:2]

        yolo_lines = []
        with open(label_file, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 8:
                    continue
                obj_type = parts[0]
                if obj_type in IGNORED_CLASSES:
                    continue
                if obj_type not in class_map:
                    continue
                cls_id = class_map[obj_type]
                x1, y1, x2, y2 = (
                    float(parts[4]),
                    float(parts[5]),
                    float(parts[6]),
                    float(parts[7]),
                )
                box_w = x2 - x1
                box_h = y2 - y1
                if box_w * box_h < min_box_area:
                    continue
                cx = (x1 + x2) / 2.0 / W
                cy = (y1 + y2) / 2.0 / H
                nw = box_w / W
                nh = box_h / H
                cx = max(0.0, min(1.0, cx))
                cy = max(0.0, min(1.0, cy))
                nw = max(0.0, min(1.0, nw))
                nh = max(0.0, min(1.0, nh))
                yolo_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        out_path = out_dir / f"{stem}.txt"
        with open(out_path, "w") as f:
            f.write("\n".join(yolo_lines) + ("\n" if yolo_lines else ""))
        converted += 1

    return converted, skipped
