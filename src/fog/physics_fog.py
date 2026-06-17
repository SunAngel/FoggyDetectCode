"""Dark Channel Prior and anisotropic fog generators.

Implements classical DCP-based fog estimation and an anisotropic
fog generator with spatially-varying beta maps.
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np


class DarkChannelPrior:
    """Classical Dark Channel Prior for haze estimation and depth recovery."""

    PATCH_SIZE: int = 15

    def dark_channel(self, img_f: np.ndarray) -> np.ndarray:
        """Compute the dark channel of an image (min over RGB, erode)."""
        dc = img_f.min(axis=2)
        kernel = np.ones((self.PATCH_SIZE, self.PATCH_SIZE), np.uint8)
        return cv2.erode(dc, kernel)

    def estimate_airlight(
        self, img_f: np.ndarray, dark: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Estimate atmospheric light from top-0.1% bright dark-channel pixels."""
        if dark is None:
            dark = self.dark_channel(img_f)
        n_bright = max(1, int(dark.size * 0.001))
        flat_dark = dark.flatten()
        flat_img = img_f.reshape(-1, 3)
        idx = np.argsort(flat_dark)[-n_bright:]
        A = np.percentile(flat_img[idx], 95, axis=0).astype(np.float32)
        return np.clip(A, 0.0, 1.0)

    def estimate_transmission(
        self,
        img_f: np.ndarray,
        airlight: np.ndarray,
        omega: float = 0.95,
    ) -> np.ndarray:
        """Estimate initial transmission map using DCP."""
        normalized = np.clip(img_f / (airlight + 1e-6), 0.0, 1.0)
        dark = self.dark_channel(normalized)
        t = 1.0 - omega * dark
        return np.clip(t, 0.0, 1.0).astype(np.float32)

    def refine_transmission(
        self, img_f: np.ndarray, transmission: np.ndarray
    ) -> np.ndarray:
        """Refine transmission map with guided filter."""
        gray = cv2.cvtColor((img_f * 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
        t_uint8 = (transmission * 255).astype(np.uint8)
        try:
            refined = cv2.ximgproc.guidedFilter(gray, t_uint8, 60, 1e-3 * 255 ** 2)
        except AttributeError:
            refined = cv2.bilateralFilter(t_uint8, 15, 40, 40)
        return np.clip(refined.astype(np.float32) / 255.0, 0.0, 1.0)

    def depth_from_transmission(
        self, transmission: np.ndarray, beta: float = 0.5
    ) -> np.ndarray:
        """Recover normalised depth from transmission map."""
        t_safe = np.clip(transmission, 1e-6, 1.0)
        depth = -np.log(t_safe) / max(beta, 1e-6)
        d_min, d_max = depth.min(), depth.max()
        if d_max > d_min:
            depth = (depth - d_min) / (d_max - d_min)
        return depth.astype(np.float32)


class AnisotropicFogGenerator:
    """Fog generator with spatially-varying (anisotropic) extinction coefficient."""

    def __init__(
        self,
        beta: float = 0.5,
        beta_variance: float = 0.15,
        airlight: Tuple[float, float, float] = (0.85, 0.88, 0.90),
        airlight_gradient: bool = True,
        poisson_scale: float = 0.005,
        gaussian_std: float = 0.008,
        use_guided_filter: bool = True,
    ) -> None:
        self.beta = beta
        self.beta_variance = beta_variance
        # airlight in BGR order
        self.airlight = np.array(airlight[::-1], dtype=np.float32)
        self.airlight_gradient = airlight_gradient
        self.poisson_scale = poisson_scale
        self.gaussian_std = gaussian_std
        self.use_guided_filter = use_guided_filter
        self._dcp = DarkChannelPrior()
        self._rng = np.random.default_rng()

    def apply(
        self,
        image_bgr: np.ndarray,
        depth_norm: Optional[np.ndarray] = None,
        beta: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Apply anisotropic fog to image.

        Returns
        -------
        foggy : ndarray uint8 BGR
        transmission : ndarray float32 [H,W]
        depth : ndarray float32 [H,W]
        """
        beta_val = float(beta if beta is not None else self.beta)
        img_f = image_bgr.astype(np.float32) / 255.0
        H, W = img_f.shape[:2]

        if depth_norm is None:
            dark = self._dcp.dark_channel(img_f)
            A = self._dcp.estimate_airlight(img_f, dark)
            t_init = self._dcp.estimate_transmission(img_f, A)
            if self.use_guided_filter:
                t_init = self._dcp.refine_transmission(img_f, t_init)
            depth_norm = self._dcp.depth_from_transmission(t_init, beta_val)

        beta_map = self._make_beta_map(beta_val, H, W)
        transmission = np.exp(-beta_map * depth_norm).astype(np.float32)
        transmission = np.clip(transmission, 0.0, 1.0)

        A = self.airlight.copy()
        if self.airlight_gradient:
            rows = np.linspace(0.0, 1.0, H, dtype=np.float32)
            gradient = 1.0 + 0.12 * (1.0 - rows)
            A_map = A[np.newaxis, :] * gradient[:, np.newaxis]
            A_map = np.broadcast_to(A_map[:, np.newaxis, :], (H, W, 3)).copy()
        else:
            A_map = np.full((H, W, 3), A, dtype=np.float32)

        t3 = transmission[:, :, np.newaxis]
        foggy = img_f * t3 + A_map * (1.0 - t3)
        foggy = self._sensor_noise(np.clip(foggy, 0.0, 1.0))
        foggy = np.clip(foggy, 0.0, 1.0)

        return (foggy * 255).astype(np.uint8), transmission, depth_norm

    def _make_beta_map(self, beta_mean: float, H: int, W: int) -> np.ndarray:
        """Single-octave Perlin-like noise beta map."""
        noise = self._rng.standard_normal((max(1, H // 8), max(1, W // 8))).astype(np.float32)
        noise = cv2.resize(noise, (W, H), interpolation=cv2.INTER_CUBIC)
        noise = cv2.GaussianBlur(noise, (0, 0), max(3, H // 16))
        n_min = noise.min()
        n_ptp = float(noise.max() - n_min)
        noise = (noise - n_min) / (n_ptp + 1e-6)
        beta_map = beta_mean + (noise - 0.5) * 2.0 * self.beta_variance
        return np.clip(beta_map, 0.01, beta_mean * 3.0).astype(np.float32)

    def _sensor_noise(self, img_f: np.ndarray) -> np.ndarray:
        k_e = int(1.0 / max(self.poisson_scale, 1e-6))
        shot = self._rng.poisson(np.clip(img_f * k_e, 0, None)).astype(np.float32) / k_e
        gauss = self._rng.normal(0.0, self.gaussian_std, img_f.shape).astype(np.float32)
        return img_f + 0.25 * (shot - img_f) + gauss
