"""Upload DENSE (Seeing Through Fog / Austria) dataset zip to HF Hub.

Step 1 — Download from Zenodo (correct 2025 URL):
    python scripts/upload_dense.py --download

Step 2 — Upload to HF Hub:
    python scripts/upload_dense.py --token hf_xxx --username SunRaymB

Or combine both:
    python scripts/upload_dense.py --download --token hf_xxx --username SunRaymB
"""

from __future__ import annotations

import argparse
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

# Try to load .env — optional, never crash if missing
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

from src.utils.logging_utils import setup_logging

log = setup_logging(name="foggydetect.upload_dense")

# Correct Zenodo download URL (updated 2025 format)
ZENODO_URL = "https://zenodo.org/records/6519750/files/STF_dataset.zip?download=1"
DEFAULT_ZIP = Path.home() / "Downloads" / "dense_austria.zip"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download + upload DENSE/STF dataset")
    p.add_argument("--stream", action="store_true",
                   help="Stream directly Zenodo → HF Hub (no local file needed)")
    p.add_argument("--download", action="store_true",
                   help="Download DENSE zip locally from Zenodo first")
    p.add_argument("--zip", default=str(DEFAULT_ZIP),
                   help=f"Path to DENSE zip file (default: {DEFAULT_ZIP})")
    p.add_argument("--token", default=os.environ.get("HF_TOKEN", ""),
                   help="HuggingFace token (or set HF_TOKEN env var)")
    p.add_argument("--username", default=os.environ.get("HF_USERNAME", ""),
                   help="HuggingFace username (or set HF_USERNAME env var)")
    p.add_argument("--repo", default="",
                   help="Override HF repo id (default: <username>/foggydetect-dataset)")
    return p.parse_args()


def stream_zenodo_to_hf(token: str, repo_id: str) -> None:
    """Stream STF_dataset.zip directly from Zenodo → HF Hub (no local file needed)."""
    try:
        from huggingface_hub import HfApi, create_repo
    except ImportError:
        log.error("huggingface_hub not installed. Run: pip install huggingface_hub")
        sys.exit(1)

    log.info("Streaming DENSE directly Zenodo → HF Hub (no local file needed)")
    log.info("URL : %s", ZENODO_URL)
    log.info("Dest: %s/dense_zips/STF_dataset.zip", repo_id)
    log.info("Expected: ~7 GB — keep this terminal open")

    api = HfApi(token=token)
    try:
        create_repo(repo_id=repo_id, repo_type="dataset",
                    token=token, exist_ok=True, private=False)
    except Exception as exc:
        log.warning("create_repo: %s", exc)

    req = urllib.request.Request(
        ZENODO_URL,
        headers={"User-Agent": "Mozilla/5.0 (compatible; FoggyDetect/1.0)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            total = int(resp.headers.get("Content-Length", 0))
            if total < 1_000_000:
                body = resp.read(2000).decode("utf-8", errors="replace")
                log.error("Zenodo returned %d bytes — likely an HTML block page.", total)
                log.error("First 200 chars: %s", body[:200])
                log.error("Zenodo is blocking programmatic access via Cloudflare.")
                log.error("Use Option B instead: download inside Kaggle notebook.")
                sys.exit(1)

            log.info("Stream size: %.1f GB", total / 1e9)

            class _ProgressStream:
                """Wrap HTTP response to report progress during upload."""
                def __init__(self, fp, total):
                    self._fp = fp
                    self._total = total
                    self._done = 0

                def read(self, n=-1):
                    chunk = self._fp.read(n)
                    self._done += len(chunk)
                    pct = self._done * 100 // self._total if self._total else 0
                    print(f"\r  {pct:3d}%  "
                          f"{self._done/1e9:.2f}/{self._total/1e9:.2f} GB",
                          end="", flush=True)
                    return chunk

                def __len__(self):
                    return self._total

            stream = _ProgressStream(resp, total)
            url = api.upload_file(
                path_or_fileobj=stream,
                path_in_repo="dense_zips/STF_dataset.zip",
                repo_id=repo_id,
                repo_type="dataset",
                token=token,
                commit_message="Upload DENSE Austria fog dataset (STF) via stream",
            )
            print()
            log.info("Stream upload complete: %s", url)

    except Exception as exc:
        print()
        log.error("Stream failed: %s", exc)
        log.error("Fallback: download in Kaggle notebook instead (Option B).")
        sys.exit(1)


def download_dense(zip_path: Path) -> None:
    """Download STF_dataset.zip from Zenodo with progress."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    log.info("Downloading DENSE from Zenodo → %s", zip_path)

    req = urllib.request.Request(
        ZENODO_URL,
        headers={"User-Agent": "Mozilla/5.0 (compatible; FoggyDetect/1.0)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            total = int(resp.headers.get("Content-Length", 0))
            if total < 1_000_000:
                log.error("Zenodo returned %d bytes — likely Cloudflare HTML block.", total)
                log.error("Download manually from Safari: https://zenodo.org/records/6519750")
                sys.exit(1)
            log.info("Downloading %.1f GB ...", total / 1e9)
            done = 0
            with open(zip_path, "wb") as f:
                while chunk := resp.read(1024 * 1024):
                    f.write(chunk)
                    done += len(chunk)
                    pct = done * 100 // total if total else 0
                    print(f"\r  {pct:3d}%  {done/1e9:.2f}/{total/1e9:.2f} GB",
                          end="", flush=True)
            print()
    except Exception as exc:
        print()
        log.error("Download failed: %s", exc)
        sys.exit(1)

    size_gb = zip_path.stat().st_size / 1e9
    log.info("Download complete: %.1f GB", size_gb)


def upload_to_hf(zip_path: Path, token: str, repo_id: str) -> None:
    """Upload zip to HuggingFace Hub."""
    try:
        from huggingface_hub import HfApi, create_repo
    except ImportError:
        log.error("huggingface_hub not installed. Run: pip install huggingface_hub")
        sys.exit(1)

    size_gb = zip_path.stat().st_size / 1e9
    log.info("Uploading %.1f GB → %s/dense_zips/STF_dataset.zip", size_gb, repo_id)

    api = HfApi(token=token)
    try:
        create_repo(repo_id=repo_id, repo_type="dataset",
                    token=token, exist_ok=True, private=False)
        log.info("HF repo ready: %s", repo_id)
    except Exception as exc:
        log.warning("create_repo: %s", exc)

    url = api.upload_file(
        path_or_fileobj=str(zip_path),
        path_in_repo="dense_zips/STF_dataset.zip",
        repo_id=repo_id,
        repo_type="dataset",
        token=token,
        commit_message="Upload DENSE Austria fog dataset (STF)",
    )
    log.info("Upload complete: %s", url)
    print(f"\n  DENSE is now on HF Hub: https://huggingface.co/datasets/{repo_id}")
    print(f"  In Kaggle notebook Cell 4b, use:")
    print(f"    from huggingface_hub import snapshot_download")
    print(f"    snapshot_download(repo_id='{repo_id}', repo_type='dataset',")
    print(f"                      allow_patterns=['dense_zips/*'],")
    print(f"                      local_dir='/kaggle/working/foggydetect/data/dense_raw')")


def main() -> None:
    args = parse_args()
    zip_path = Path(args.zip).expanduser().resolve()

    token = args.token
    if not token:
        log.error("No HF token. Pass --token hf_xxx or set HF_TOKEN in .env")
        sys.exit(1)
    username = args.username
    if not username:
        log.error("No HF username. Pass --username YourName or set HF_USERNAME in .env")
        sys.exit(1)
    repo_id = args.repo or f"{username}/foggydetect-dataset"

    # Stream mode — no local file needed
    if args.stream:
        stream_zenodo_to_hf(token, repo_id)
        return

    # Download step
    if args.download:
        download_dense(zip_path)
    elif not zip_path.exists():
        log.error("Zip not found: %s", zip_path)
        log.error("Run with --download to fetch from Zenodo, or provide --zip <path>")
        log.error("")
        log.error("Correct Zenodo URL (2025):")
        log.error("  %s", ZENODO_URL)
        log.error("")
        log.error("Manual download:")
        log.error("  curl -L '%s' -o '%s'", ZENODO_URL, zip_path)
        sys.exit(1)

    # Validate zip size
    size_gb = zip_path.stat().st_size / 1e9
    if size_gb < 0.5:
        log.error("File is only %.0f MB — not a valid DENSE zip.", size_gb * 1000)
        log.error("Re-download with: python scripts/upload_dense.py --download")
        sys.exit(1)
    log.info("DENSE zip found: %.1f GB at %s", size_gb, zip_path)

    # Upload step
    upload_to_hf(zip_path, token, repo_id)


if __name__ == "__main__":
    main()
