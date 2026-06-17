"""Pick one demo image per class from project data/raw/ and data/foggy/."""

from __future__ import annotations

from pathlib import Path

CLASS_NAMES = ["Car", "Pedestrian", "Cyclist", "Van", "Truck", "Cat", "Dog", "Deer"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def _label_classes(lbl_path: Path) -> set[int]:
    return {
        int(line.split()[0])
        for line in lbl_path.read_text().strip().splitlines()
        if line.strip() and line.split()[0].isdigit()
    }


def _resolve_image(stem: str, source: str, root: Path, beta_tag: str = "beta_0p50") -> Path | None:
    if source == "raw":
        base = root / "data" / "raw" / "images"
    else:
        base = root / "data" / "foggy" / beta_tag / "images"
    for ext in IMG_EXTS:
        p = base / f"{stem}{ext}"
        if p.is_file():
            return p
    return None


def discover_demo_samples(root: Path) -> list[dict]:
    """One image per class; prefer single-class labels and distinct stems."""
    raw_lbl = root / "data" / "raw" / "labels"
    found: dict[int, dict] = {}
    used_stems: set[str] = set()

    if not raw_lbl.is_dir():
        return []

    entries: list[tuple[int, str, set[int]]] = []
    for lbl in sorted(raw_lbl.glob("*.txt")):
        classes = _label_classes(lbl)
        for cls_id in classes:
            if cls_id < len(CLASS_NAMES):
                entries.append((cls_id, lbl.stem, classes))

    for cls_id in range(len(CLASS_NAMES)):
        candidates = [(stem, classes) for cid, stem, classes in entries if cid == cls_id]
        if not candidates:
            continue

        def score(item: tuple[str, set[int]]) -> tuple:
            stem, classes = item
            reused = stem in used_stems
            single = len(classes) == 1
            return (reused, 0 if single else 1, len(classes), stem)

        stem, classes = min(candidates, key=score)
        if not _resolve_image(stem, "raw", root):
            continue
        used_stems.add(stem)
        found[cls_id] = {
            "stem": stem,
            "source": "raw",
            "class_id": cls_id,
            "class_name": CLASS_NAMES[cls_id],
            "label": CLASS_NAMES[cls_id],
            "url": f"/api/demo_image?stem={stem}&source=raw",
            "multi_class": len(classes) > 1,
        }

    foggy = None
    for tag in ("beta_0p50", "beta_0p10", "beta_2p50"):
        fog_dir = root / "data" / "foggy" / tag / "images"
        if fog_dir.is_dir():
            imgs = sorted(p for p in fog_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
            if imgs:
                foggy = {
                    "stem": imgs[0].stem,
                    "source": "foggy",
                    "beta_tag": tag,
                    "class_id": -1,
                    "class_name": "Foggy",
                    "label": f"Foggy ({tag.replace('_', '.')})",
                    "url": f"/api/demo_image?stem={imgs[0].stem}&source=foggy&beta_tag={tag}",
                }
                break

    samples = [found[k] for k in sorted(found)]
    if foggy:
        samples.append(foggy)
    return samples
