"""Hugging Face Hub workflow: setup, upload, download."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv()

from src.storage.hf_hub_manager import HFHubManager
from src.utils.logging_utils import setup_logging


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Hugging Face Hub workflow")
    p.add_argument("--setup", action="store_true", help="Create HF repos")
    p.add_argument("--upload", action="store_true", help="Upload model + results")
    p.add_argument("--download", action="store_true", help="Download model weights")
    p.add_argument("--upload-dataset", action="store_true", help="Upload foggy dataset")
    p.add_argument("--weights", default=None, help="Model weights .pt path")
    p.add_argument("--onnx", default=None, help="ONNX export path")
    p.add_argument("--dataset-dir", default="data/foggy/", help="Foggy dataset directory")
    p.add_argument("--results-dir", default="outputs/results/", help="Results directory")
    p.add_argument("--local-dir", default="outputs/checkpoints/", help="Download destination")
    p.add_argument("--token", default=None, help="HF token (defaults to HF_TOKEN env)")
    p.add_argument("--username", default=None, help="HF username (defaults to HF_USERNAME env)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    log = setup_logging(name="foggydetect.hf_workflow")

    token = args.token or os.environ.get("HF_TOKEN", "")
    username = args.username or os.environ.get("HF_USERNAME", "")

    if not username:
        log.error("HF_USERNAME not set. Use --username or set HF_USERNAME in .env")
        sys.exit(1)

    mgr = HFHubManager(token=token, username=username)

    if args.setup:
        log.info("Setting up Hugging Face repos ...")
        mgr.setup_repos()

    if args.upload_dataset:
        if not Path(args.dataset_dir).exists():
            log.error("Dataset directory not found: %s", args.dataset_dir)
            sys.exit(1)
        log.info("Uploading dataset ...")
        mgr.upload_dataset(args.dataset_dir)

    if args.upload:
        extra = []
        if args.onnx and Path(args.onnx).exists():
            extra.append(args.onnx)
        if args.weights and Path(args.weights).exists():
            log.info("Uploading model weights: %s", args.weights)
            mgr.upload_model(args.weights, extra_files=extra or None)
        if Path(args.results_dir).exists():
            log.info("Uploading results: %s", args.results_dir)
            mgr.upload_results(args.results_dir)

    if args.download:
        log.info("Downloading model weights ...")
        local = mgr.download_model(local_dir=args.local_dir)
        log.info("Saved to: %s", local)

    print("\nNext step: python app.py  (serve the web demo)")


if __name__ == "__main__":
    main()
