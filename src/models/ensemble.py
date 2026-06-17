"""Fog density estimator using dark-channel prior."""

from __future__ import annotations

import cv2
import numpy as np


def _fog_label(score: float) -> str:
    if score < 0.15:
        return "clear"
    if score < 0.40:
        return "light"
    if score < 0.80:
        return "moderate"
    if score < 1.60:
        return "dense"
    if score < 3.00:
        return "very_dense"
    return "extreme"


class FogDensityEstimator:
    """Estimates fog density from an image using dark channel prior."""

    def estimate(self, img_bgr: np.ndarray) -> dict:
        """Return fog density estimate with label and score."""
        img = img_bgr.astype(np.float32) / 255.0
        dark = np.min(img, axis=2)
        patch = cv2.erode(dark, np.ones((15, 15), np.uint8))
        airlight = float(np.percentile(patch, 99.9))
        fog_score = max(0.0, min(3.0, airlight * 3.0))
        return {
            "beta": round(fog_score, 2),
            "fog_score": fog_score,
            "label": _fog_label(fog_score),
        }
