"""Hugging Face Hub storage manager for FoggyDetect datasets and models."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List, Optional

from huggingface_hub import HfApi, create_repo, hf_hub_download, snapshot_download
from src.utils.logging_utils import setup_logging


class HFHubManager:
    """Manages uploads/downloads to/from Hugging Face Hub.

    Repos follow naming convention:
        {username}/foggydetect-dataset  (dataset)
        {username}/foggydetect-models   (model weights)
    """

    DATASET_REPO_SUFFIX = "foggydetect-dataset"
    MODEL_REPO_SUFFIX = "foggydetect-models"

    def __init__(
        self,
        token: Optional[str] = None,
        username: Optional[str] = None,
    ) -> None:
        self.token = token or os.environ.get("HF_TOKEN", "")
        self.username = username or os.environ.get("HF_USERNAME", "")
        self.api = HfApi(token=self.token or None)
        self.log = setup_logging(name="foggydetect.hf")

    # ── Repo setup ──────────────────────────────────────────────────────────

    def setup_repos(self) -> None:
        """Create dataset and model repos if they don't exist."""
        for suffix, repo_type in [
            (self.DATASET_REPO_SUFFIX, "dataset"),
            (self.MODEL_REPO_SUFFIX, "model"),
        ]:
            repo_id = f"{self.username}/{suffix}"
            try:
                create_repo(
                    repo_id=repo_id,
                    repo_type=repo_type,
                    token=self.token,
                    exist_ok=True,
                    private=False,
                )
                self.log.info("Repo ready: %s", repo_id)
            except Exception as exc:
                self.log.warning("Could not create repo %s: %s", repo_id, exc)

    # ── Upload ──────────────────────────────────────────────────────────────

    def upload_dataset(
        self,
        local_dir: str,
        path_in_repo: str = "foggy_images",
        commit_message: str = "Upload foggy dataset",
    ) -> str:
        """Upload a local directory to the dataset repo."""
        repo_id = f"{self.username}/{self.DATASET_REPO_SUFFIX}"
        self.log.info("Uploading dataset from %s -> %s/%s", local_dir, repo_id, path_in_repo)
        url = self.api.upload_folder(
            folder_path=local_dir,
            repo_id=repo_id,
            repo_type="dataset",
            path_in_repo=path_in_repo,
            commit_message=commit_message,
            token=self.token,
        )
        self.log.info("Dataset uploaded: %s", url)
        return url

    def upload_model(
        self,
        weights_path: str,
        model_name: str = "foggydetect_best.pt",
        commit_message: str = "Upload FoggyDetect model weights",
        extra_files: Optional[List[str]] = None,
    ) -> str:
        """Upload model weights and optional extra files to the model repo."""
        repo_id = f"{self.username}/{self.MODEL_REPO_SUFFIX}"
        self.log.info("Uploading model weights: %s", weights_path)
        url = self.api.upload_file(
            path_or_fileobj=weights_path,
            path_in_repo=model_name,
            repo_id=repo_id,
            repo_type="model",
            commit_message=commit_message,
            token=self.token,
        )
        if extra_files:
            for ef in extra_files:
                self.api.upload_file(
                    path_or_fileobj=ef,
                    path_in_repo=Path(ef).name,
                    repo_id=repo_id,
                    repo_type="model",
                    token=self.token,
                )
        self.log.info("Model uploaded: %s", url)
        return url

    def upload_results(
        self,
        results_dir: str,
        commit_message: str = "Upload evaluation results",
    ) -> str:
        """Upload evaluation results directory to the model repo."""
        repo_id = f"{self.username}/{self.MODEL_REPO_SUFFIX}"
        url = self.api.upload_folder(
            folder_path=results_dir,
            repo_id=repo_id,
            repo_type="model",
            path_in_repo="results",
            commit_message=commit_message,
            token=self.token,
        )
        self.log.info("Results uploaded: %s", url)
        return url

    # ── Download ────────────────────────────────────────────────────────────

    def download_model(
        self,
        model_name: str = "foggydetect_best.pt",
        local_dir: str = "outputs/checkpoints/",
    ) -> str:
        """Download model weights from HF Hub."""
        repo_id = f"{self.username}/{self.MODEL_REPO_SUFFIX}"
        out_dir = Path(local_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.log.info("Downloading %s from %s", model_name, repo_id)
        local_path = hf_hub_download(
            repo_id=repo_id,
            filename=model_name,
            repo_type="model",
            token=self.token or None,
            local_dir=str(out_dir),
        )
        self.log.info("Downloaded to %s", local_path)
        return local_path

    def download_dataset(
        self,
        local_dir: str = "data/foggy/",
    ) -> str:
        """Snapshot-download the entire dataset repo."""
        repo_id = f"{self.username}/{self.DATASET_REPO_SUFFIX}"
        out_dir = Path(local_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.log.info("Downloading dataset from %s -> %s", repo_id, out_dir)
        local_path = snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            token=self.token or None,
            local_dir=str(out_dir),
        )
        self.log.info("Dataset downloaded to %s", local_path)
        return local_path

    # ── Metadata ────────────────────────────────────────────────────────────

    def push_metadata(self, metadata: dict, filename: str = "metadata.json") -> None:
        """Push a metadata JSON to the model repo."""
        import io
        repo_id = f"{self.username}/{self.MODEL_REPO_SUFFIX}"
        content = json.dumps(metadata, indent=2).encode()
        self.api.upload_file(
            path_or_fileobj=io.BytesIO(content),
            path_in_repo=filename,
            repo_id=repo_id,
            repo_type="model",
            token=self.token,
        )
        self.log.info("Metadata pushed: %s/%s", repo_id, filename)
