"""PyTorch dataset for foggy object detection.

8-class unified scheme:
    0:Car  1:Pedestrian  2:Cyclist  3:Van  4:Truck
    5:Cat  6:Dog  7:Deer
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import List, Optional, Tuple

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset

from src.fog.physics_fog import AnisotropicFogGenerator


class FoggyDetectionDataset(Dataset):
    """Dataset that optionally applies on-the-fly fog augmentation.

    Parameters
    ----------
    image_paths     : list of absolute paths to images
    label_dir       : directory containing YOLO-format .txt label files
    img_size        : resize target (square)
    is_train        : if True, apply augmentation and fog
    fog_prob        : probability of applying fog per image
    beta_range      : (min, max) beta for random fog
    depth_dir       : optional directory with .npy depth maps
    use_physics_fog : if True, use AnisotropicFogGenerator; else skip fog
    """

    def __init__(
        self,
        image_paths: List[str],
        label_dir: str,
        img_size: int = 640,
        is_train: bool = True,
        fog_prob: float = 0.7,
        beta_range: Tuple[float, float] = (0.05, 1.5),
        depth_dir: Optional[str] = None,
        use_physics_fog: bool = True,
    ) -> None:
        self.image_paths = image_paths
        self.label_dir = Path(label_dir)
        self.img_size = img_size
        self.is_train = is_train
        self.fog_prob = fog_prob
        self.beta_range = beta_range
        self.depth_dir = Path(depth_dir) if depth_dir else None
        self.use_physics_fog = use_physics_fog

        self._fog_gen = AnisotropicFogGenerator() if use_physics_fog else None

        if is_train:
            self._transform = A.Compose(
                [
                    A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05, p=0.5),
                    A.HorizontalFlip(p=0.5),
                    A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
                    A.MotionBlur(blur_limit=7, p=0.2),
                    A.Resize(img_size, img_size),
                    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                    ToTensorV2(),
                ],
                bbox_params=A.BboxParams(
                    format="yolo", label_fields=["class_labels"], min_visibility=0.1
                ),
            )
        else:
            self._transform = A.Compose(
                [
                    A.Resize(img_size, img_size),
                    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                    ToTensorV2(),
                ],
                bbox_params=A.BboxParams(
                    format="yolo", label_fields=["class_labels"], min_visibility=0.1
                ),
            )

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        img_path = Path(self.image_paths[idx])
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            img_bgr = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        # Load YOLO labels
        label_file = self.label_dir / f"{img_path.stem}.txt"
        boxes, class_labels = [], []
        if label_file.exists():
            with open(label_file) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        cls = int(parts[0])
                        cx, cy, w, h = map(float, parts[1:])
                        boxes.append([cx, cy, w, h])
                        class_labels.append(cls)

        # On-the-fly fog augmentation during training
        if self.is_train and self.use_physics_fog and random.random() < self.fog_prob:
            beta = random.uniform(*self.beta_range)
            depth = None
            if self.depth_dir is not None:
                dep_path = self.depth_dir / f"{img_path.stem}.npy"
                if dep_path.exists():
                    depth = np.load(str(dep_path))
            assert self._fog_gen is not None
            foggy_bgr, _, _ = self._fog_gen.apply(img_bgr, depth_norm=depth, beta=beta)
            img_rgb = cv2.cvtColor(foggy_bgr, cv2.COLOR_BGR2RGB)

        result = self._transform(
            image=img_rgb,
            bboxes=boxes,
            class_labels=class_labels,
        )

        tensor = result["image"]
        bboxes = result["bboxes"]
        labels = result["class_labels"]

        if bboxes:
            label_array = np.array(
                [[c, *b] for c, b in zip(labels, bboxes)], dtype=np.float32
            )
        else:
            label_array = np.zeros((0, 5), dtype=np.float32)

        return tensor, label_array, str(img_path)
