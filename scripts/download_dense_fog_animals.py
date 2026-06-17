#!/usr/bin/env python3
"""Download animal images and create dense fog (beta=2.5) samples.

Fetches Cat/Dog from COCO val2017 and Deer from Wikimedia Commons,
saves clear images + YOLO labels to data/raw/, then foggy outputs to
data/foggy/beta_2p50/.

Usage:
    python scripts/download_dense_fog_animals.py
    python scripts/download_dense_fog_animals.py --count 10
"""

from __future__ import annotations

import argparse
import json
import ssl
import sys
import urllib.request
import zipfile
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.fog.photorealistic_fog import PhotorealisticFogEngine

BETA = 2.5
BETA_TAG = "beta_2p50"
CLASS_NAMES = ["Car", "Pedestrian", "Cyclist", "Van", "Truck", "Cat", "Dog", "Deer"]
# FoggyDetect class ids
ANIMAL_CLS = {"cat": 5, "dog": 6, "deer": 7}
# COCO category ids
COCO_CLS = {17: "cat", 18: "dog"}

COCO_ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
COCO_IMG_BASE = "http://images.cocodataset.org/val2017"

# Stable Wikimedia Commons deer photos (CC licensed)
# Deer photos (Pexels, free to use)
DEER_URLS = [
    "https://images.pexels.com/photos/145939/pexels-photo-145939.jpeg",
    "https://images.pexels.com/photos/358457/pexels-photo-358457.jpeg",
    "https://images.pexels.com/photos/1661179/pexels-photo-1661179.jpeg",
    "https://images.pexels.com/photos/213399/pexels-photo-213399.jpeg",
]

_SSL_CTX = ssl.create_default_context()
try:
    import certifi
    _SSL_CTX.load_verify_locations(certifi.where())
except ImportError:
    _SSL_CTX.check_hostname = False
    _SSL_CTX.verify_mode = ssl.CERT_NONE


def _urlopen(req: urllib.request.Request, timeout: int = 120):
    return urllib.request.urlopen(req, timeout=timeout, context=_SSL_CTX)


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return
    print(f"  downloading {url[:70]}...")
    req = urllib.request.Request(url, headers={"User-Agent": "FoggyDetect/1.0"})
    with _urlopen(req, timeout=120) as resp:
        dest.write_bytes(resp.read())


def _load_coco_val_annotations(cache: Path) -> dict:
    ann_zip = cache / "annotations_trainval2017.zip"
    ann_json = cache / "instances_val2017.json"
    if not ann_json.exists():
        _download(COCO_ANN_URL, ann_zip)
        with zipfile.ZipFile(ann_zip) as zf:
            with zf.open("annotations/instances_val2017.json") as f:
                ann_json.write_bytes(f.read())
    return json.loads(ann_json.read_text())


def _coco_to_yolo(bbox: list, w: int, h: int, cls_id: int) -> str:
    x, y, bw, bh = bbox
    cx = (x + bw / 2) / w
    cy = (y + bh / 2) / h
    return f"{cls_id} {cx:.6f} {cy:.6f} {bw/w:.6f} {bh/h:.6f}"


def _pick_coco_animals(coco: dict, n_cat: int, n_dog: int) -> list[dict]:
    """Pick val images with cat/dog annotations."""
    img_by_id = {im["id"]: im for im in coco["images"]}
    by_animal: dict[str, list] = defaultdict(list)
    pool = max(n_cat, n_dog, 4)

    for ann in coco["annotations"]:
        coco_cat = ann["category_id"]
        if coco_cat not in COCO_CLS:
            continue
        animal = COCO_CLS[coco_cat]
        if len(by_animal[animal]) >= pool:
            continue
        im = img_by_id[ann["image_id"]]
        by_animal[animal].append({
            "animal": animal,
            "file_name": im["file_name"],
            "width": im["width"],
            "height": im["height"],
            "bbox": ann["bbox"],
            "cls_id": ANIMAL_CLS[animal],
        })

    picks = []
    picks.extend(by_animal["cat"][:n_cat])
    picks.extend(by_animal["dog"][:n_dog])
    return picks


def _fetch_image_bytes(file_name: str) -> bytes:
    url = f"{COCO_IMG_BASE}/{file_name}"
    req = urllib.request.Request(url, headers={"User-Agent": "FoggyDetect/1.0"})
    with _urlopen(req, timeout=60) as resp:
        return resp.read()


def main() -> None:
    parser = argparse.ArgumentParser(description="Dense fog animal samples (beta=2.5)")
    parser.add_argument("--count", type=int, default=10, help="Total images (split across Cat/Dog/Deer)")
    parser.add_argument("--beta", type=float, default=BETA)
    args = parser.parse_args()

    n_cat = max(1, args.count // 3)
    n_dog = max(1, args.count // 3)
    n_deer = max(1, args.count - n_cat - n_dog)

    raw_img = ROOT / "data" / "raw" / "images"
    raw_lbl = ROOT / "data" / "raw" / "labels"
    fog_img = ROOT / "data" / "foggy" / BETA_TAG / "images"
    fog_lbl = ROOT / "data" / "foggy" / BETA_TAG / "labels"
    cache = ROOT / "data" / "_hf_cache" / "coco"
    for d in (raw_img, raw_lbl, fog_img, fog_lbl):
        d.mkdir(parents=True, exist_ok=True)

    print("Loading COCO val annotations...")
    coco = _load_coco_val_annotations(cache)
    coco_picks = _pick_coco_animals(coco, n_cat, n_dog)

    engine = PhotorealisticFogEngine()
    created = 0
    idx = 0

    print(f"\nCreating {args.count} dense fog animal images (beta={args.beta}):\n")

    # Cat + Dog from COCO
    seen: dict[str, int] = {"cat": 0, "dog": 0, "deer": 0}
    for pick in coco_picks:
        animal = pick["animal"]
        if seen[animal] >= (n_cat if animal == "cat" else n_dog):
            continue
        idx += 1
        stem = f"animal_{animal}_{idx:02d}"
        clear_path = raw_img / f"{stem}.jpg"
        fog_path = fog_img / f"dense_{stem}.jpg"
        if clear_path.exists() and fog_path.exists():
            seen[animal] += 1
            created += 1
            continue
        try:
            data = _fetch_image_bytes(pick["file_name"])
            arr = np.frombuffer(data, np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                print(f"  skip {stem} (decode failed)")
                continue

            h, w = img.shape[:2]
            yolo = _coco_to_yolo(pick["bbox"], w, h, pick["cls_id"])
            clear_path = raw_img / f"{stem}.jpg"
            cv2.imwrite(str(clear_path), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            (raw_lbl / f"{stem}.txt").write_text(yolo + "\n")

            foggy, meta = engine.synthesize(img, beta=args.beta, seed=idx)
            fog_path = fog_img / f"dense_{stem}.jpg"
            cv2.imwrite(str(fog_path), foggy, [cv2.IMWRITE_JPEG_QUALITY, 90])
            (fog_lbl / f"dense_{stem}.txt").write_text(yolo + "\n")

            seen[animal] += 1
            created += 1
            print(f"  {created:2d}. {animal.capitalize():5s}  {stem}  (vis ~{meta['visibility_km']:.1f} km)")
        except Exception as exc:
            print(f"  skip {stem}: {exc}")

    # Deer from Wikimedia
    for url in DEER_URLS:
        if seen["deer"] >= n_deer or created >= args.count:
            break
        idx += 1
        stem = f"animal_deer_{idx:02d}"
        clear_path = raw_img / f"{stem}.jpg"
        fog_path = fog_img / f"dense_{stem}.jpg"
        if clear_path.exists() and fog_path.exists():
            seen["deer"] += 1
            created += 1
            continue
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "FoggyDetect/1.0"})
            with _urlopen(req, timeout=60) as resp:
                data = resp.read()
            arr = np.frombuffer(data, np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                continue

            h, w = img.shape[:2]
            # centre crop bbox covering most of animal scene
            yolo = f"{ANIMAL_CLS['deer']} 0.5 0.5 0.85 0.85"
            clear_path = raw_img / f"{stem}.jpg"
            cv2.imwrite(str(clear_path), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            (raw_lbl / f"{stem}.txt").write_text(yolo + "\n")

            foggy, meta = engine.synthesize(img, beta=args.beta, seed=idx + 100)
            fog_path = fog_img / f"dense_{stem}.jpg"
            cv2.imwrite(str(fog_path), foggy, [cv2.IMWRITE_JPEG_QUALITY, 90])
            (fog_lbl / f"dense_{stem}.txt").write_text(yolo + "\n")

            seen["deer"] += 1
            created += 1
            print(f"  {created:2d}. Deer   {stem}  (vis ~{meta['visibility_km']:.1f} km)")
        except Exception as exc:
            print(f"  skip deer {stem}: {exc}")

    if created < args.count:
        extra = args.count - created
        print(f"\n  Adding {extra} more cat/dog from COCO (deer sources unavailable)...")
        extra_picks = _pick_coco_animals(coco, n_cat + extra // 2 + 1, n_dog + extra // 2 + 1)
        for pick in extra_picks:
            if created >= args.count:
                break
            animal = pick["animal"]
            if seen[animal] >= (n_cat + 2 if animal == "cat" else n_dog + 2):
                continue
            idx += 1
            stem = f"animal_{animal}_{idx:02d}"
            clear_path = raw_img / f"{stem}.jpg"
            fog_path = fog_img / f"dense_{stem}.jpg"
            if clear_path.exists():
                continue
            try:
                data = _fetch_image_bytes(pick["file_name"])
                arr = np.frombuffer(data, np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is None:
                    continue
                h, w = img.shape[:2]
                yolo = _coco_to_yolo(pick["bbox"], w, h, pick["cls_id"])
                cv2.imwrite(str(clear_path), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                (raw_lbl / f"{stem}.txt").write_text(yolo + "\n")
                foggy, meta = engine.synthesize(img, beta=args.beta, seed=idx + 200)
                cv2.imwrite(str(fog_path), foggy, [cv2.IMWRITE_JPEG_QUALITY, 90])
                (fog_lbl / f"dense_{stem}.txt").write_text(yolo + "\n")
                seen[animal] += 1
                created += 1
                print(f"  {created:2d}. {animal.capitalize():5s}  {stem}  (vis ~{meta['visibility_km']:.1f} km)")
            except Exception as exc:
                print(f"  skip {stem}: {exc}")
    print(f"\nDone: {created} animal images")
    print(f"  Clear:  data/raw/images/animal_*.jpg")
    print(f"  Foggy:  data/foggy/{BETA_TAG}/images/dense_animal_*.jpg")
    print(f"  Labels: Cat={seen['cat']}  Dog={seen['dog']}  Deer={seen['deer']}")
    if created:
        print("\nRestart Flask — demo samples will now include Cat/Dog/Deer")


if __name__ == "__main__":
    main()
