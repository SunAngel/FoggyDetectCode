"""make_fog_dataset.py — Generate a synthetic foggy dataset using TenEffectFogEngine.

Takes a directory of clean images + YOLO labels and produces:
  - Foggy images at N beta levels (10-effect photorealistic pipeline)
  - Preserved YOLO labels (fog does not change bounding boxes)
  - Optional intermediate visualisations (depth maps, transmission maps)
  - dataset.yaml for YOLO training
  - stats.json with per-level quality metrics
  - effects_config.json recording which of the 10 effects were active

Output structure
----------------
<output>/
  beta_0p10/
    images/   ← foggy images
    labels/   ← YOLO .txt (identical to source)
    depth/    ← MAGMA-colourised depth maps  (--save-intermediates)
    trans/    ← COOL-colourised transmission (--save-intermediates)
  beta_0p50/
    ...
  combined/   ← all betas merged into one split (--combined)
    images/
    labels/
  dataset.yaml
  stats.json
  effects_config.json

Usage
-----
  python scripts/make_fog_dataset.py \\
      --images  data/raw/images \\
      --labels  data/raw/labels \\
      --output  data/fog_synthetic \\
      --beta    0.1 0.3 0.5 1.0 1.5 2.5 \\
      --workers 4 \\
      --save-intermediates \\
      --combined

  # Disable specific effects:
  python scripts/make_fog_dataset.py ... --disable sensor_noise dof_blur

  # Disable all except core (depth + physics + koschmieder):
  python scripts/make_fog_dataset.py ... --preset minimal
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.fog.fog_effects import TenEffectFogEngine, FogEffectConfig, EFFECT_CATALOG


# ── Presets ───────────────────────────────────────────────────────────────────

PRESETS: Dict[str, Dict[str, bool]] = {
    "full": {e["key"]: True for e in EFFECT_CATALOG},
    "minimal": {
        "depth": True, "airlight": True,
        "dcp_transmission": False, "guided_filter": False,
        "physics_transmission": True, "transmission_blend": False,
        "dof_blur": False, "airlight_gradient": False,
        "koschmieder": True, "sensor_noise": False,
    },
    "no_noise": {e["key"]: True for e in EFFECT_CATALOG} | {"sensor_noise": False},
    "no_dof": {e["key"]: True for e in EFFECT_CATALOG} | {"dof_blur": False},
    "physics_only": {
        "depth": True, "airlight": False,
        "dcp_transmission": False, "guided_filter": False,
        "physics_transmission": True, "transmission_blend": False,
        "dof_blur": False, "airlight_gradient": False,
        "koschmieder": True, "sensor_noise": False,
    },
}

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}


# ── Argument parsing ──────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate synthetic foggy dataset using TenEffectFogEngine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--images",  required=True, help="Clean image directory")
    p.add_argument("--labels",  required=True, help="YOLO label directory (.txt files)")
    p.add_argument("--output",  required=True, help="Output root directory")
    p.add_argument(
        "--beta", nargs="+", type=float,
        default=[0.1, 0.3, 0.5, 1.0, 1.5, 2.5],
        help="Fog extinction coefficients β (default: 0.1 0.3 0.5 1.0 1.5 2.5)",
    )
    p.add_argument("--workers", type=int, default=4, help="Parallel workers")
    p.add_argument("--save-intermediates", action="store_true",
                   help="Save depth maps and transmission maps per image")
    p.add_argument("--combined", action="store_true",
                   help="Merge all beta levels into a single combined/ split")
    p.add_argument(
        "--preset", choices=list(PRESETS.keys()), default="full",
        help="Effect preset: full | minimal | no_noise | no_dof | physics_only",
    )
    p.add_argument(
        "--disable", nargs="*", default=[],
        metavar="EFFECT_KEY",
        help="Disable specific effects by key (overrides preset). "
             "Keys: depth airlight dcp_transmission guided_filter "
             "physics_transmission transmission_blend dof_blur "
             "airlight_gradient koschmieder sensor_noise",
    )
    p.add_argument("--class-names", nargs="*", default=None,
                   help="Class names for dataset.yaml (default: 8-class FoggyDetect scheme)")
    p.add_argument("--seed", type=int, default=None,
                   help="Random seed for reproducibility")
    p.add_argument("--limit", type=int, default=None,
                   help="Process only first N images (for testing)")
    return p.parse_args()


# ── Worker ────────────────────────────────────────────────────────────────────

def _process_one(
    img_path: Path,
    label_dir: Path,
    out_beta_dir: Path,
    beta: float,
    cfg: FogEffectConfig,
    save_intermediates: bool,
    engine: TenEffectFogEngine,
) -> Dict:
    import cv2

    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        return {"status": "skip", "reason": "unreadable", "path": str(img_path)}

    out_img_dir = out_beta_dir / "images"
    out_lbl_dir = out_beta_dir / "labels"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    # Apply 10-effect fog
    cfg_copy = FogEffectConfig(**{
        k: getattr(cfg, k) for k in cfg.__dataclass_fields__
    })
    cfg_copy.beta = beta
    cfg_copy.return_intermediates = save_intermediates

    result = engine.apply(img_bgr, cfg=cfg_copy)
    foggy = result["final"]
    meta  = result["metadata"]

    # Save foggy image
    cv2.imwrite(str(out_img_dir / img_path.name), foggy)

    # Copy YOLO label (fog doesn't change bounding boxes)
    src_lbl = label_dir / f"{img_path.stem}.txt"
    dst_lbl = out_lbl_dir / f"{img_path.stem}.txt"
    if src_lbl.exists():
        shutil.copy2(str(src_lbl), str(dst_lbl))
    else:
        dst_lbl.write_text("")

    # Optionally save intermediates
    if save_intermediates and result.get("intermediates"):
        interm = result["intermediates"]
        if "depth_map" in interm:
            d_dir = out_beta_dir / "depth"
            d_dir.mkdir(exist_ok=True)
            cv2.imwrite(str(d_dir / img_path.name), interm["depth_map"])
        if "transmission_blended" in interm:
            t_dir = out_beta_dir / "trans"
            t_dir.mkdir(exist_ok=True)
            cv2.imwrite(str(t_dir / img_path.name), interm["transmission_blended"])
        if "noisy_image" in interm:
            n_dir = out_beta_dir / "noise_vis"
            n_dir.mkdir(exist_ok=True)
            cv2.imwrite(str(n_dir / img_path.name), interm["noisy_image"])

    return {
        "status": "ok",
        "path": str(img_path),
        "beta": beta,
        "visibility_km": meta["visibility_km"],
        "transmission_mean": meta["transmission_mean"],
        "transmission_min": meta["transmission_min"],
        "fog_label": meta["fog_label"],
        "effects_applied": result["effects_applied"],
        "elapsed_ms": result["elapsed_ms"],
    }


# ── Dataset YAML ──────────────────────────────────────────────────────────────

DEFAULT_CLASS_NAMES = [
    "Car", "Pedestrian", "Cyclist", "Van", "Truck",
    "Cat", "Dog", "Deer",
]


def _write_dataset_yaml(
    out_root: Path,
    beta_dirs: List[str],
    class_names: List[str],
    combined: bool,
) -> None:
    import yaml  # type: ignore

    splits: Dict = {}
    if combined:
        splits["train"] = "combined/images"
        splits["val"]   = "combined/images"
    else:
        # Use smallest beta as val, rest as train
        sorted_betas = sorted(beta_dirs)
        splits["train"] = [f"{b}/images" for b in sorted_betas[1:]]
        splits["val"]   = f"{sorted_betas[0]}/images"

    data = {
        "path": str(out_root.resolve()),
        "nc": len(class_names),
        "names": class_names,
        **splits,
    }
    yaml_path = out_root / "dataset.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)
    print(f"  dataset.yaml → {yaml_path}")


# ── Combined split ─────────────────────────────────────────────────────────────

def _build_combined(out_root: Path, beta_dirs: List[str]) -> None:
    comb_img = out_root / "combined" / "images"
    comb_lbl = out_root / "combined" / "labels"
    comb_img.mkdir(parents=True, exist_ok=True)
    comb_lbl.mkdir(parents=True, exist_ok=True)
    n = 0
    for bd in beta_dirs:
        for img in (out_root / bd / "images").glob("*"):
            # Rename to include beta tag to avoid name collisions
            dst = comb_img / f"{bd}__{img.name}"
            if not dst.exists():
                shutil.copy2(img, dst)
            lbl = (out_root / bd / "labels" / img.with_suffix(".txt").name)
            if lbl.exists():
                shutil.copy2(lbl, comb_lbl / f"{bd}__{lbl.name}")
            n += 1
    print(f"  Combined split: {n} images → {comb_img}")


# ── Stats ─────────────────────────────────────────────────────────────────────

def _write_stats(out_root: Path, all_results: List[Dict], cfg: FogEffectConfig) -> None:
    by_beta: Dict[float, list] = defaultdict(list)
    for r in all_results:
        if r["status"] == "ok":
            by_beta[r["beta"]].append(r)

    per_level = {}
    for beta, entries in sorted(by_beta.items()):
        t_means = [e["transmission_mean"] for e in entries]
        t_mins  = [e["transmission_min"]  for e in entries]
        times   = [e["elapsed_ms"]        for e in entries]
        per_level[f"beta_{beta:.2f}"] = {
            "beta": beta,
            "fog_label": entries[0]["fog_label"] if entries else "",
            "visibility_km": 3.912 / beta / 1000,
            "n_images": len(entries),
            "transmission_mean_avg": round(sum(t_means) / len(t_means), 4),
            "transmission_min_avg":  round(sum(t_mins)  / len(t_mins),  4),
            "avg_ms_per_image":      round(sum(times)   / len(times),   2),
            "effects_applied": entries[0]["effects_applied"] if entries else [],
        }

    stats = {
        "total_images": sum(len(v) for v in by_beta.values()),
        "n_beta_levels": len(by_beta),
        "n_skipped": sum(1 for r in all_results if r["status"] != "ok"),
        "per_level": per_level,
        "effects_config": {
            k: getattr(cfg, k) for k in
            [e["key"] for e in EFFECT_CATALOG]
        },
    }
    stats_path = out_root / "stats.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"  stats.json → {stats_path}")
    return stats


# ── Effects config ────────────────────────────────────────────────────────────

def _write_effects_config(out_root: Path, cfg: FogEffectConfig) -> None:
    ecfg = {
        "preset_applied": True,
        "beta_levels": "see stats.json",
        "effects": [
            {
                "id": e["id"],
                "key": e["key"],
                "name": e["name"],
                "enabled": getattr(cfg, e["key"]),
                "physics": e["physics"],
            }
            for e in EFFECT_CATALOG
        ],
    }
    path = out_root / "effects_config.json"
    with open(path, "w") as f:
        json.dump(ecfg, f, indent=2)
    print(f"  effects_config.json → {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    image_dir = Path(args.images)
    label_dir = Path(args.labels)
    out_root  = Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)

    # Collect images
    images = sorted(p for p in image_dir.rglob("*") if p.suffix.lower() in IMG_EXTS)
    if args.limit:
        images = images[: args.limit]
    if not images:
        print(f"ERROR: No images found in {image_dir}")
        sys.exit(1)

    # Build effect config from preset + disable overrides
    effects_enabled = dict(PRESETS[args.preset])
    for key in (args.disable or []):
        if key in effects_enabled:
            effects_enabled[key] = False
        else:
            print(f"WARNING: unknown effect key '{key}', ignoring")

    cfg = FogEffectConfig(seed=args.seed, return_intermediates=args.save_intermediates)
    for key, val in effects_enabled.items():
        setattr(cfg, key, val)

    class_names = args.class_names or DEFAULT_CLASS_NAMES

    # Print plan
    print("\n" + "=" * 62)
    print("  FoggyDetect — 10-Effect Dataset Generator")
    print("=" * 62)
    print(f"  Images      : {len(images)} in {image_dir}")
    print(f"  Beta levels : {args.beta}")
    print(f"  Output      : {out_root}")
    print(f"  Workers     : {args.workers}")
    print(f"  Preset      : {args.preset}")
    enabled_keys = [k for k, v in effects_enabled.items() if v]
    print(f"  Effects ON  : {len(enabled_keys)} / 10  ({', '.join(enabled_keys)})")
    print(f"  Intermediates: {'yes' if args.save_intermediates else 'no'}")
    print(f"  Combined    : {'yes' if args.combined else 'no'}")
    print("=" * 62 + "\n")

    engine = TenEffectFogEngine()
    all_results: List[Dict] = []
    beta_dirs: List[str] = []
    t_start = time.time()

    for beta in sorted(args.beta):
        beta_tag = f"beta_{beta:.2f}".replace(".", "p")
        beta_dirs.append(beta_tag)
        out_beta = out_root / beta_tag
        visibility = 3.912 / beta / 1000
        print(f"  β={beta:.2f}  ({visibility:.2f} km visibility)  →  {beta_tag}/")

        # Build list of tasks
        tasks = [
            (img, label_dir, out_beta, beta, cfg, args.save_intermediates, engine)
            for img in images
        ]

        level_results = []
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futures = {ex.submit(_process_one, *t): t[0] for t in tasks}
            done = 0
            for fut in as_completed(futures):
                try:
                    r = fut.result()
                except Exception as exc:
                    r = {"status": "error", "reason": str(exc), "path": str(futures[fut]), "beta": beta}
                level_results.append(r)
                done += 1
                if done % 100 == 0 or done == len(images):
                    ok = sum(1 for x in level_results if x["status"] == "ok")
                    print(f"    {done}/{len(images)} processed  ({ok} ok)")

        ok_n = sum(1 for r in level_results if r["status"] == "ok")
        print(f"    Done: {ok_n}/{len(images)} ok\n")
        all_results.extend(level_results)

    # Optional combined split
    if args.combined:
        print("  Building combined/ split ...")
        _build_combined(out_root, beta_dirs)

    # dataset.yaml
    print("  Writing dataset files ...")
    try:
        _write_dataset_yaml(out_root, beta_dirs, class_names, args.combined)
    except ImportError:
        print("  WARNING: pyyaml not installed, skipping dataset.yaml")

    # stats.json
    stats = _write_stats(out_root, all_results, cfg)

    # effects_config.json
    _write_effects_config(out_root, cfg)

    elapsed = time.time() - t_start
    total_imgs = stats["total_images"]

    print("\n" + "=" * 62)
    print("  Dataset generation complete")
    print("=" * 62)
    print(f"  Total foggy images   : {total_imgs}")
    print(f"  Beta levels          : {len(beta_dirs)}")
    print(f"  Skipped              : {stats['n_skipped']}")
    print(f"  Elapsed              : {elapsed:.1f}s  ({total_imgs/elapsed:.1f} img/s)")
    print(f"\n  Output: {out_root.resolve()}")
    print("\n  Per-level summary:")
    for lvl, info in stats["per_level"].items():
        print(f"    {lvl:<18} {info['n_images']:>5} images  "
              f"trans={info['transmission_mean_avg']:.3f}  "
              f"vis={info['visibility_km']:.2f}km  "
              f"{info['fog_label']}")
    print("\n  Train the model:")
    print(f"    yolo train model=yolov8m.pt data={out_root}/dataset.yaml epochs=100 imgsz=640")
    print("=" * 62 + "\n")


if __name__ == "__main__":
    main()
