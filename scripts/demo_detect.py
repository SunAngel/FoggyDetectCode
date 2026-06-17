"""demo_detect.py — Run FoggyDetect on an image and draw colored bounding boxes.

Usage:
    python scripts/demo_detect.py --image path/to/image.jpg
    python scripts/demo_detect.py --image path/to/image.jpg --fog 1.5
    python scripts/demo_detect.py --image path/to/image.jpg --fog 1.5 --dehaze dehazenet
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

# ── 8-class scheme ────────────────────────────────────────────────────────────
CLASS_NAMES = {
    0: "Car",
    1: "Pedestrian",
    2: "Cyclist",
    3: "Van",
    4: "Truck",
    5: "Cat",
    6: "Dog",
    7: "Deer",
}

# Color per class (BGR) — vehicles = blue palette, animals = warm palette
CLASS_COLORS = {
    "Car":        (0,   200,   0),    # green
    "Pedestrian": (255, 128,   0),    # orange
    "Cyclist":    (0,   128, 255),    # sky blue
    "Van":        (180,   0, 255),    # purple
    "Truck":      (255,   0, 128),    # pink-red
    "Cat":        (0,   220, 255),    # cyan
    "Dog":        (30,  180,  30),    # dark green
    "Deer":       (0,   165, 255),    # orange
}

GROUP_COLORS = {
    "Vehicle": (0, 220, 0),
    "Animal":  (0, 200, 255),
}


def draw_boxes(
    image: np.ndarray,
    detections: list[dict],
    line_thickness: int = 2,
    font_scale: float = 0.55,
    show_conf: bool = True,
) -> np.ndarray:
    """Draw colored bounding boxes + labels on image."""
    out = image.copy()
    H, W = out.shape[:2]

    for det in detections:
        cls_name  = det["class"]
        cls_id    = det["class_id"]
        conf      = det["confidence"]
        x1, y1, x2, y2 = det["bbox"]

        color = CLASS_COLORS.get(cls_name, (0, 255, 0))
        group = "Animal" if cls_id >= 5 else "Vehicle"

        # Draw box
        cv2.rectangle(out, (x1, y1), (x2, y2), color, line_thickness)

        # Build label text
        label = f"{cls_name} {conf:.0%}" if show_conf else cls_name

        # Label background
        (tw, th), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
        )
        label_y = max(y1 - 4, th + baseline + 4)
        cv2.rectangle(
            out,
            (x1, label_y - th - baseline - 4),
            (x1 + tw + 4, label_y),
            color, -1,  # filled
        )

        # Label text (white on colored background)
        cv2.putText(
            out, label,
            (x1 + 2, label_y - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale,
            (255, 255, 255), 1, cv2.LINE_AA,
        )

    return out


def draw_legend(image: np.ndarray) -> np.ndarray:
    """Draw a class legend in the top-right corner."""
    out    = image.copy()
    H, W   = out.shape[:2]
    pad    = 10
    row_h  = 22
    box_w  = 160
    n_cls  = len(CLASS_NAMES)
    legend_h = n_cls * row_h + pad * 2

    # Semi-transparent overlay
    overlay = out.copy()
    cv2.rectangle(overlay, (W - box_w - pad, pad),
                  (W - pad, pad + legend_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, out, 0.25, 0, out)

    for i, (cls_id, cls_name) in enumerate(CLASS_NAMES.items()):
        color  = CLASS_COLORS[cls_name]
        y      = pad * 2 + i * row_h
        # Color swatch
        cv2.rectangle(out, (W - box_w, y), (W - box_w + 14, y + 14), color, -1)
        # Name
        cv2.putText(out, cls_name, (W - box_w + 18, y + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)

    return out


def draw_summary(image: np.ndarray, detections: list[dict], elapsed_ms: float) -> np.ndarray:
    """Draw detection count summary at the bottom."""
    from collections import Counter
    out = image.copy()
    H, W = out.shape[:2]

    counts = Counter(d["class"] for d in detections)
    summary_parts = [f"{cls}: {n}" for cls, n in sorted(counts.items())]
    summary = "  |  ".join(summary_parts) if summary_parts else "No detections"
    footer  = f"Detected: {summary}   [{elapsed_ms:.0f} ms]"

    # Background bar
    bar_h = 28
    cv2.rectangle(out, (0, H - bar_h), (W, H), (20, 20, 20), -1)
    cv2.putText(out, footer, (10, H - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    return out


def run_detection(
    image_path: str,
    weights: str,
    conf_thresh: float = 0.25,
    fog_beta: float = 0.0,
    dehaze_method: str = "none",
    save_path: str | None = None,
    show: bool = True,
) -> None:
    import time

    # Load image
    img = cv2.imread(image_path)
    if img is None:
        print(f"ERROR: Cannot read image: {image_path}")
        sys.exit(1)

    display = img.copy()
    print(f"Image: {image_path}  ({img.shape[1]}×{img.shape[0]})")

    # Apply fog
    if fog_beta > 0:
        from src.fog.fog_effects import TenEffectFogEngine, FogEffectConfig
        engine = TenEffectFogEngine()
        cfg    = FogEffectConfig(beta=fog_beta, return_intermediates=False)
        result = engine.apply(img, cfg=cfg)
        display = result["final"]
        vis_km  = result["metadata"]["visibility_km"]
        print(f"Fog applied: β={fog_beta:.2f}  visibility={vis_km:.2f} km")

    # Dehaze
    if dehaze_method != "none":
        import torch
        from src.enhancement.dehazer import FogEnhancer
        import cv2 as _cv2

        enhancer   = FogEnhancer(method=dehaze_method)
        img_rgb    = _cv2.cvtColor(display, _cv2.COLOR_BGR2RGB).astype("float32") / 255.0
        t          = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0)
        enhanced_t = enhancer.enhance(t)
        arr        = enhanced_t.squeeze(0).permute(1, 2, 0).cpu().numpy()
        display    = _cv2.cvtColor((arr * 255).astype("uint8"), _cv2.COLOR_RGB2BGR)
        print(f"Dehazing: {dehaze_method} ({enhancer.num_parameters():,} params)")

    # Run YOLO detection
    from ultralytics import YOLO
    model = YOLO(weights)
    print(f"Model: {weights}")

    t0      = time.perf_counter()
    results = model.predict(display, conf=conf_thresh, verbose=False)
    elapsed = (time.perf_counter() - t0) * 1000

    # Parse detections
    detections = []
    r = results[0]
    if r.boxes is not None:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            cls_id   = int(box.cls[0])
            conf_val = float(box.conf[0])
            cls_name = CLASS_NAMES.get(cls_id, f"cls{cls_id}")
            detections.append({
                "class":      cls_name,
                "class_id":   cls_id,
                "confidence": round(conf_val, 4),
                "bbox":       [x1, y1, x2, y2],
            })

    print(f"\nDetections ({len(detections)}) in {elapsed:.1f} ms:")
    for d in detections:
        x1,y1,x2,y2 = d["bbox"]
        grp = "Animal" if d["class_id"] >= 5 else "Vehicle"
        print(f"  [{grp}] {d['class']:<12} conf={d['confidence']:.2%}  "
              f"box=({x1},{y1})-({x2},{y2})")

    # Draw visualization
    vis = draw_boxes(display, detections)
    vis = draw_legend(vis)
    vis = draw_summary(vis, detections, elapsed)

    # Save
    if save_path is None:
        stem     = Path(image_path).stem
        tag      = f"_fog{fog_beta:.1f}" if fog_beta > 0 else ""
        dtag     = f"_{dehaze_method}"   if dehaze_method != "none" else ""
        save_path = str(Path(image_path).parent / f"{stem}{tag}{dtag}_detect.jpg")

    cv2.imwrite(save_path, vis, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"\nSaved: {save_path}")

    # Show (optional)
    if show:
        cv2.imshow("FoggyDetect — Object Detection", vis)
        print("Press any key to close...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="FoggyDetect bounding-box demo")
    p.add_argument("--image",   required=True,  help="Input image path")
    p.add_argument("--weights", default="",     help="YOLOv8 weights path (auto-finds best.pt)")
    p.add_argument("--conf",    type=float, default=0.25, help="Confidence threshold")
    p.add_argument("--fog",     type=float, default=0.0,  help="Apply fog with this beta (0=none)")
    p.add_argument("--dehaze",  default="none",
                   choices=["none","dehazenet","dehazeformer"],
                   help="Apply dehazing before detection")
    p.add_argument("--save",    default=None,   help="Output image path")
    p.add_argument("--no-show", action="store_true", help="Don't open display window")
    return p.parse_args()


def _find_weights() -> str:
    """Auto-find best.pt in common locations."""
    candidates = [
        ROOT / "models/foggydetect_best.pt",
        ROOT / "outputs/kitti_v1/weights/best.pt",
        *sorted(ROOT.rglob("best.pt"), key=lambda p: p.stat().st_size, reverse=True),
    ]
    for c in candidates:
        if c.exists() and c.stat().st_size > 1_000_000:
            return str(c)
    return "yolov8m.pt"   # fallback: pretrained COCO model


if __name__ == "__main__":
    args = parse_args()
    weights = args.weights or _find_weights()
    print(f"Using weights: {weights}")

    run_detection(
        image_path=args.image,
        weights=weights,
        conf_thresh=args.conf,
        fog_beta=args.fog,
        dehaze_method=args.dehaze,
        save_path=args.save,
        show=not args.no_show,
    )
