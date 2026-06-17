#!/usr/bin/env python3
"""Export demo thumbnails from project data/raw/ into web/samples/.

Usage:
    python scripts/export_demo_samples.py
    python scripts/export_demo_samples.py --copy   # also copy full images for offline demo
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.utils.demo_samples import CLASS_NAMES, discover_demo_samples, _resolve_image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--copy", action="store_true", help="Copy full images to web/samples/")
    args = parser.parse_args()

    raw_imgs = ROOT / "data" / "raw" / "images"
    if not raw_imgs.is_dir():
        print(f"No {raw_imgs} — run Kaggle notebook or prepare_kitti.py first.")
        return

    out = ROOT / "web" / "samples"
    out.mkdir(parents=True, exist_ok=True)
    samples = discover_demo_samples(ROOT)

    print("Demo images from YOUR project data:\n")
    for s in samples:
        if s.get("class_id", 0) < 0:
            continue
        path = _resolve_image(s["stem"], s["source"], ROOT)
        if not path:
            continue
        note = " (multi-object scene)" if s.get("multi_class") else ""
        print(f"  {s['class_name']:<12}  {path.name}{note}  →  {s['url']}")
        if args.copy:
            dst = out / f"{s['class_name'].lower()}_{path.stem}{path.suffix}"
            shutil.copy2(path, dst)
            print(f"               copied → {dst.relative_to(ROOT)}")

    missing = [CLASS_NAMES[i] for i in range(len(CLASS_NAMES)) if i not in {s["class_id"] for s in samples}]
    if missing:
        print(f"\nMissing locally (no labels in data/raw/): {', '.join(missing)}")
        print("  → Cat/Dog/Deer were fogged on Kaggle only. Copy data/foggy/ from Kaggle to demo them here.")

    if not samples:
        print("  (no labelled images found in data/raw/)")
    elif not args.copy:
        print("\nTip: restart Flask and open http://127.0.0.1:5001 — thumbnails load from /api/demo_samples")


if __name__ == "__main__":
    main()
