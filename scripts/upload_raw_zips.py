"""Upload raw KITTI zips + Cityscapes images directly to HF Hub.

Run when local disk is full and you can't extract zips locally.
Kaggle will download + extract these on the remote GPU machine.

Usage:
    python3 scripts/upload_raw_zips.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv()

from huggingface_hub import HfApi, create_repo
from src.utils.logging_utils import setup_logging

log = setup_logging(name="foggydetect.upload_zips")

TOKEN    = os.environ.get("HF_TOKEN", "")
USERNAME = os.environ.get("HF_USERNAME", "")
REPO_ID  = f"{USERNAME}/foggydetect-dataset"

UPLOADS = [
    # (local_path,                                         path_in_repo)
    (Path.home() / "Downloads/data_object_image_2.zip",  "kitti_zips/data_object_image_2.zip"),
    (Path.home() / "Downloads/data_object_label_2.zip",  "kitti_zips/data_object_label_2.zip"),
]

# Also upload already-extracted Cityscapes No_Fog images (500 images, no labels yet)
CITYSCAPES_DIR = ROOT / "data/raw/foggy_cityscapes/Foggy_Cityscapes/No_Fog"


def main() -> None:
    if not TOKEN or not USERNAME:
        log.error("HF_TOKEN or HF_USERNAME not set in .env")
        sys.exit(1)

    api = HfApi(token=TOKEN)

    # Ensure repo exists
    try:
        create_repo(repo_id=REPO_ID, repo_type="dataset",
                    token=TOKEN, exist_ok=True, private=False)
        log.info("Repo ready: %s", REPO_ID)
    except Exception as exc:
        log.warning("create_repo: %s", exc)

    # Upload KITTI zips
    for local_path, repo_path in UPLOADS:
        if not local_path.exists():
            log.warning("Not found, skipping: %s", local_path)
            continue
        size_gb = local_path.stat().st_size / 1e9
        log.info("Uploading %s (%.1f GB) → %s ...", local_path.name, size_gb, repo_path)
        url = api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=repo_path,
            repo_id=REPO_ID,
            repo_type="dataset",
            token=TOKEN,
            commit_message=f"Upload {local_path.name}",
        )
        log.info("Done: %s", url)

    # Upload Cityscapes clear images (500 small PNGs)
    if CITYSCAPES_DIR.exists():
        images = sorted(CITYSCAPES_DIR.glob("*.png"))
        log.info("Uploading %d Cityscapes No_Fog images ...", len(images))
        url = api.upload_folder(
            folder_path=str(CITYSCAPES_DIR),
            repo_id=REPO_ID,
            repo_type="dataset",
            path_in_repo="cityscapes/images",
            commit_message="Upload Cityscapes No_Fog images",
            token=TOKEN,
        )
        log.info("Cityscapes images uploaded: %s", url)
    else:
        log.info("Cityscapes No_Fog dir not found, skipping.")

    print("\nAll uploads complete!")
    print(f"Repo: https://huggingface.co/datasets/{REPO_ID}")
    print("\nNext: the Kaggle notebook will download + extract these automatically.")
    print("Make sure Cell 4 of foggydetect_training.ipynb uses the updated download logic.")


if __name__ == "__main__":
    main()
