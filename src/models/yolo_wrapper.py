"""YOLOv8 wrapper for foggy detection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import torch


MODEL_MAP: Dict[str, str] = {
    "yolov8n": "yolov8n.pt",
    "yolov8s": "yolov8s.pt",
    "yolov8m": "yolov8m.pt",
    "yolov8l": "yolov8l.pt",
    "yolov8x": "yolov8x.pt",
}


class FoggyYOLO:
    """YOLOv8 wrapper with fog-aware training and evaluation."""

    def __init__(
        self,
        model_name: str = "yolov8m",
        weights: Optional[str] = None,
        num_classes: int = 8,
        device: str = "",
    ) -> None:
        from ultralytics import YOLO

        self.model_name = model_name
        self.num_classes = num_classes

        if weights and Path(weights).exists():
            self.model = YOLO(weights)
        else:
            base = MODEL_MAP.get(model_name, "yolov8m.pt")
            self.model = YOLO(base)

        if not device:
            if torch.cuda.is_available():
                device = "0"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device
        self._weights_path: Optional[Path] = None

    def train(self, cfg: dict):
        """Train the model using a config dict."""
        training = cfg.get("training", {})
        dataset = cfg.get("dataset", {})
        output = cfg.get("output", {})

        project = output.get("project", "outputs/")
        name = output.get("name", "foggydetect_run")

        resume_path = training.get("resume")

        train_kwargs = dict(
            data=dataset.get("yaml", "configs/dataset.yaml"),
            epochs=int(training.get("epochs", 100)),
            batch=int(training.get("batch_size", 16)),
            imgsz=int(training.get("imgsz", 640)),
            optimizer=training.get("optimizer", "AdamW"),
            lr0=float(training.get("lr0", 0.001)),
            lrf=float(training.get("lrf", 0.01)),
            momentum=float(training.get("momentum", 0.937)),
            weight_decay=float(training.get("weight_decay", 0.0005)),
            warmup_epochs=float(training.get("warmup_epochs", 3)),
            patience=int(training.get("patience", 20)),
            amp=bool(training.get("amp", True)),
            cos_lr=bool(training.get("cos_lr", True)),
            label_smoothing=float(training.get("label_smoothing", 0.1)),
            close_mosaic=int(training.get("close_mosaic", 10)),
            hsv_h=float(cfg.get("augmentation", {}).get("hsv_h", 0.015)),
            hsv_s=float(cfg.get("augmentation", {}).get("hsv_s", 0.7)),
            hsv_v=float(cfg.get("augmentation", {}).get("hsv_v", 0.4)),
            fliplr=float(cfg.get("augmentation", {}).get("fliplr", 0.5)),
            mosaic=float(cfg.get("augmentation", {}).get("mosaic", 1.0)),
            mixup=float(cfg.get("augmentation", {}).get("mixup", 0.1)),
            save_period=int(output.get("save_period", 10)),
            plots=bool(output.get("plots", True)),
            project=project,
            name=name,
            device=self.device,
            workers=int(output.get("workers", 8)),
            seed=int(output.get("seed", 42)),
            resume=bool(resume_path),
        )

        if resume_path:
            # Ultralytics resume: re-instantiate model from last.pt
            from ultralytics import YOLO as _YOLO
            self.model = _YOLO(resume_path)

        results = self.model.train(**train_kwargs)

        best_pt = Path(project) / name / "weights" / "best.pt"
        if best_pt.exists():
            self._weights_path = best_pt
        return results

    def evaluate(
        self,
        data_yaml: str,
        split: str = "test",
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 640,
    ) -> Dict:
        """Run validation and return metrics dict."""
        results = self.model.val(
            data=data_yaml,
            split=split,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            device=self.device,
        )
        metrics = results.results_dict
        per_class = {}
        try:
            for i, cls_name in enumerate(results.names.values()):
                ap = results.box.ap_class_index
                if i < len(ap):
                    per_class[cls_name] = float(results.box.ap50[i])
        except Exception:
            pass

        return {
            "mAP50": float(metrics.get("metrics/mAP50(B)", 0.0)),
            "mAP50_95": float(metrics.get("metrics/mAP50-95(B)", 0.0)),
            "precision": float(metrics.get("metrics/precision(B)", 0.0)),
            "recall": float(metrics.get("metrics/recall(B)", 0.0)),
            "per_class_mAP50": per_class,
        }

    def predict(
        self,
        source,
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 640,
        save: bool = False,
    ):
        """Run inference on source."""
        return self.model.predict(
            source=source,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            save=save,
            device=self.device,
        )

    def export(self, format: str = "onnx", output_dir: Optional[str] = None) -> Path:
        """Export model to ONNX or other format."""
        path = self.model.export(format=format, device=self.device)
        exported = Path(path)
        if output_dir is not None:
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            dest = out / exported.name
            exported.rename(dest)
            return dest
        return exported

    @property
    def weights_path(self) -> Optional[Path]:
        return self._weights_path
