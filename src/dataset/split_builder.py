"""Build train/val/test splits from a foggy dataset directory."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def build_splits(
    foggy_dir: str,
    splits_dir: str,
    ratio: Tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 42,
    include_clear: bool = False,
    clear_image_dir: Optional[str] = None,
) -> Dict[str, List[str]]:
    """Build train/val/test split files.

    Scans foggy_dir for beta_* subdirectories, collects image stems, splits
    them and writes train.txt, val.txt, test.txt.

    Parameters
    ----------
    foggy_dir       : root directory containing beta_* subdirectories
    splits_dir      : where to write the split .txt files
    ratio           : (train, val, test) fractions, must sum to 1
    seed            : random seed for reproducibility
    include_clear   : if True, add clear images to training set
    clear_image_dir : directory of clear images (required if include_clear)

    Returns
    -------
    dict with keys 'train', 'val', 'test' -> list of absolute image paths
    """
    foggy_root = Path(foggy_dir)
    splits_root = Path(splits_dir)
    splits_root.mkdir(parents=True, exist_ok=True)

    # Discover beta dirs
    beta_dirs = sorted([d for d in foggy_root.iterdir() if d.is_dir() and d.name.startswith("beta_")])
    if not beta_dirs:
        raise FileNotFoundError(f"No beta_* directories found in {foggy_dir}")

    # Collect stems from first beta dir (support both flat and images/ subdirectory)
    first_dir = beta_dirs[0]
    if (first_dir / "images").is_dir():
        first_dir = first_dir / "images"
    extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    all_stems = sorted(
        p.stem for p in first_dir.iterdir() if p.suffix.lower() in extensions
    )
    if not all_stems:
        raise FileNotFoundError(f"No images found in {first_dir}")

    rng = random.Random(seed)
    rng.shuffle(all_stems)

    n = len(all_stems)
    n_train = int(n * ratio[0])
    n_val = int(n * ratio[1])
    train_stems = all_stems[:n_train]
    val_stems = all_stems[n_train: n_train + n_val]
    test_stems = all_stems[n_train + n_val:]

    def _img_dir(bdir: Path) -> Path:
        """Return the images subdirectory if it exists, else the dir itself."""
        return bdir / "images" if (bdir / "images").is_dir() else bdir

    # For training: all fog levels
    train_paths: List[str] = []
    for stem in train_stems:
        for bdir in beta_dirs:
            for ext in extensions:
                candidate = _img_dir(bdir) / f"{stem}{ext}"
                if candidate.exists():
                    train_paths.append(str(candidate.resolve()))
                    break

    # For val/test: beta closest to 0.5
    def _beta_value(d: Path) -> float:
        try:
            return float(d.name.replace("beta_", "").replace("p", "."))
        except ValueError:
            return 999.0

    best_dir = min(beta_dirs, key=lambda d: abs(_beta_value(d) - 0.5))

    val_paths: List[str] = []
    for stem in val_stems:
        for ext in extensions:
            candidate = _img_dir(best_dir) / f"{stem}{ext}"
            if candidate.exists():
                val_paths.append(str(candidate.resolve()))
                break

    test_paths: List[str] = []
    for stem in test_stems:
        for ext in extensions:
            candidate = _img_dir(best_dir) / f"{stem}{ext}"
            if candidate.exists():
                test_paths.append(str(candidate.resolve()))
                break

    # Optionally add clear images to training
    if include_clear and clear_image_dir is not None:
        clear_root = Path(clear_image_dir)
        for p in sorted(clear_root.iterdir()):
            if p.suffix.lower() in extensions:
                train_paths.append(str(p.resolve()))

    splits = {"train": train_paths, "val": val_paths, "test": test_paths}
    for split_name, paths in splits.items():
        out_file = splits_root / f"{split_name}.txt"
        with open(out_file, "w") as f:
            f.write("\n".join(paths) + "\n")

    return splits
