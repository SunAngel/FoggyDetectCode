"""Synthesize foggy images from a clear image directory."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.fog.physics_fog import AnisotropicFogGenerator
from src.utils.logging_utils import setup_logging


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Synthesize foggy images")
    p.add_argument("--input", required=True, help="Input image directory")
    p.add_argument("--labels", required=True, help="YOLO labels directory")
    p.add_argument("--output", required=True, help="Output root directory")
    p.add_argument("--depth", default=None, help="Optional depth .npy directory")
    p.add_argument(
        "--beta", nargs="+", type=float,
        default=[0.1, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0],
        help="Beta values for fog levels",
    )
    p.add_argument(
        "--method", choices=["uniform", "koschmieder", "anisotropic"],
        default="anisotropic", help="Fog synthesis method",
    )
    p.add_argument("--workers", type=int, default=4, help="Number of parallel workers")
    return p.parse_args()


def process_image(
    img_path: Path,
    label_dir: Path,
    out_root: Path,
    depth_dir: Path | None,
    beta: float,
    fog_gen: AnisotropicFogGenerator,
) -> dict:
    import cv2
    import numpy as np

    label = f"beta_{beta:.2f}".replace(".", "p")
    out_img_dir = out_root / label / "images"
    out_lbl_dir = out_root / label / "labels"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    img = cv2.imread(str(img_path))
    if img is None:
        return {"status": "skip", "path": str(img_path)}

    depth = None
    if depth_dir is not None:
        dep = depth_dir / f"{img_path.stem}.npy"
        if dep.exists():
            depth = np.load(str(dep))

    foggy, transmission, _ = fog_gen.apply(img, depth_norm=depth, beta=beta)
    cv2.imwrite(str(out_img_dir / img_path.name), foggy)

    # Copy label
    src_label = label_dir / f"{img_path.stem}.txt"
    dst_label = out_lbl_dir / f"{img_path.stem}.txt"
    if src_label.exists():
        shutil.copy(str(src_label), str(dst_label))
    else:
        dst_label.write_text("")

    return {
        "status": "ok",
        "path": str(img_path),
        "beta": beta,
        "transmission_mean": float(transmission.mean()),
    }


def main() -> None:
    args = parse_args()
    log = setup_logging(name="foggydetect.synthesize")

    input_dir = Path(args.input)
    label_dir = Path(args.labels)
    out_root = Path(args.output)
    depth_dir = Path(args.depth) if args.depth else None

    extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    image_paths = sorted(p for p in input_dir.iterdir() if p.suffix.lower() in extensions)
    log.info("Found %d images, %d beta levels", len(image_paths), len(args.beta))

    all_meta = []
    for beta in args.beta:
        fog_gen = AnisotropicFogGenerator(beta=beta)
        log.info("Processing β=%.2f with %d workers ...", beta, args.workers)
        tasks = [
            (img_path, label_dir, out_root, depth_dir, beta, fog_gen)
            for img_path in image_paths
        ]
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futures = {ex.submit(process_image, *t): t[0] for t in tasks}
            for fut in as_completed(futures):
                try:
                    meta = fut.result()
                    all_meta.append(meta)
                except Exception as exc:
                    log.warning("Error processing %s: %s", futures[fut], exc)

    meta_path = out_root / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump(all_meta, f, indent=2)
    log.info("Metadata saved to %s", meta_path)

    ok = sum(1 for m in all_meta if m.get("status") == "ok")
    log.info("Done: %d/%d successful", ok, len(all_meta))

    print(f"\nNext step: python scripts/build_splits.py --foggy {args.output} --output data/splits/")


if __name__ == "__main__":
    main()
