#!/usr/bin/env python3
"""Download 10 dense-fog (beta=2.5) sample images into data/foggy/beta_2p50/.

Uses clear images from local data/raw/ or HF Hub cityscapes, then applies
the project's PhotorealisticFogEngine at dense fog level (beta=2.5).

Usage:
    python scripts/download_dense_fog_samples.py
    python scripts/download_dense_fog_samples.py --count 10 --source hf
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from huggingface_hub import hf_hub_download
from src.fog.photorealistic_fog import PhotorealisticFogEngine

BETA = 2.5
BETA_TAG = "beta_2p50"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
HF_REPO = f"{os.environ.get('HF_USERNAME', 'SunRaymB')}/foggydetect-dataset"


def _pick_local_sources(n: int) -> list[tuple[Path, Path | None]]:
    """Return (image_path, label_path_or_none) from data/raw/."""
    img_dir = ROOT / "data" / "raw" / "images"
    lbl_dir = ROOT / "data" / "raw" / "labels"
    if not img_dir.is_dir():
        return []

    picks: list[tuple[Path, Path | None]] = []
    # Prefer KITTI numeric then cityscapes
    for pattern in ("[0-9]*.png", "cs_*.png"):
        for img in sorted(img_dir.glob(pattern)):
            if len(picks) >= n:
                break
            lbl = lbl_dir / f"{img.stem}.txt"
            picks.append((img, lbl if lbl.exists() else None))
        if len(picks) >= n:
            break
    return picks[:n]


def _download_hf_cityscapes(n: int, cache: Path) -> list[tuple[Path, None]]:
    token = os.environ.get("HF_TOKEN") or None
    cache.mkdir(parents=True, exist_ok=True)
    out: list[tuple[Path, None]] = []
    for i in range(1, n + 1):
        repo_path = f"cityscapes/images/{i:03d}.png"
        local = hf_hub_download(
            repo_id=HF_REPO,
            filename=repo_path,
            repo_type="dataset",
            token=token,
            local_dir=str(cache),
        )
        out.append((Path(local), None))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Create dense fog sample images (beta=2.5)")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--source", choices=["local", "hf", "auto"], default="auto")
    parser.add_argument("--beta", type=float, default=BETA)
    args = parser.parse_args()

    out_img = ROOT / "data" / "foggy" / BETA_TAG / "images"
    out_lbl = ROOT / "data" / "foggy" / BETA_TAG / "labels"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    sources: list[tuple[Path, Path | None]] = []
    if args.source in ("local", "auto"):
        sources = _pick_local_sources(args.count)
    if len(sources) < args.count and args.source in ("hf", "auto"):
        need = args.count - len(sources)
        cache = ROOT / "data" / "_hf_cache" / "cityscapes"
        sources.extend(_download_hf_cityscapes(need, cache))

    if not sources:
        print("No source images found. Add data/raw/images or set --source hf")
        sys.exit(1)

    engine = PhotorealisticFogEngine()
    print(f"Creating {len(sources)} dense fog images (beta={args.beta}) → {out_img.relative_to(ROOT)}/\n")

    for idx, (src, lbl) in enumerate(sources, 1):
        img = cv2.imread(str(src))
        if img is None:
            print(f"  skip {src.name} (unreadable)")
            continue

        foggy, meta = engine.synthesize(img, beta=args.beta, seed=idx)
        stem = f"dense_{idx:02d}_{src.stem}"
        dst_img = out_img / f"{stem}.jpg"
        cv2.imwrite(str(dst_img), foggy, [cv2.IMWRITE_JPEG_QUALITY, 90])

        if lbl and lbl.exists():
            shutil.copy2(lbl, out_lbl / f"{stem}.txt")

        vis = meta["visibility_km"]
        print(f"  {idx:2d}. {src.name} → {dst_img.name}  (visibility ~{vis:.1f} km)")

    print(f"\nDone. {len(list(out_img.glob('*.jpg')))} images in data/foggy/{BETA_TAG}/")
    print("Web demo will pick these up via /api/demo_samples")


if __name__ == "__main__":
    main()
