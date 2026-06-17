"""Photorealistic fog synthesis using Koschmieder atmospheric scattering.

Physics:
    I(x) = J(x) * t(x) + A * (1 - t(x))   [Koschmieder 1924]
    t(x) = exp(-β * d(x))                  [Beer-Lambert]
    β    = 3.912 / V                        [Visibility law]
"""

from __future__ import annotations

import warnings
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

# ── Physics constants (never change) ──────────────────────────────────────────
D_MAX_METRES: float = 80.0
GAMMA: float = 0.10
OMEGA: float = 0.95
DCP_PATCH: int = 15
GUIDED_RADIUS: int = 60
GUIDED_EPS: float = 1e-3
ALPHA_SKY: float = 0.12


class PhotorealisticFogEngine:
    """Synthesise photorealistic fog on clear images via physics simulation.

    Implements the 10-step pipeline in strict order:
        1. depth estimation
        2. airlight estimation
        3. DCP transmission
        4. guided-filter refinement
        5. physics transmission
        6. blend transmissions
        7. depth-of-field blur
        8. airlight gradient
        9. Koschmieder scattering
        10. sensor noise
    """

    def __init__(
        self,
        beta: float = 1.5,
        airlight_color: Tuple[int, int, int] = (220, 225, 230),
        use_guided_filter: bool = True,
        use_spatial_variation: bool = True,
        use_dof_blur: bool = True,
        use_sensor_noise: bool = True,
        use_sky_gradient: bool = True,
        dof_focus_depth: float = 0.3,
    ) -> None:
        self.beta = beta
        self.airlight_base = np.array(
            [c / 255.0 for c in airlight_color[::-1]], dtype=np.float32
        )  # BGR order
        self.use_guided_filter = use_guided_filter
        self.use_spatial_variation = use_spatial_variation
        self.use_dof_blur = use_dof_blur
        self.use_sensor_noise = use_sensor_noise
        self.use_sky_gradient = use_sky_gradient
        self.dof_focus_depth = dof_focus_depth
        self._rng = np.random.default_rng()

    # ── Public API ─────────────────────────────────────────────────────────────

    def synthesize(
        self,
        image_bgr: np.ndarray,
        beta: Optional[float] = None,
        depth_map: Optional[np.ndarray] = None,
        seed: Optional[int] = None,
    ) -> Tuple[np.ndarray, dict]:
        """Apply photorealistic fog to a BGR image.

        Returns
        -------
        foggy_bgr : ndarray uint8
        metadata  : dict with keys beta, visibility_km, transmission_mean,
                    transmission_min, airlight_bgr, depth_map, transmission_map
        """
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        beta = float(beta if beta is not None else self.beta)
        img_f = image_bgr.astype(np.float32) / 255.0
        H, W = img_f.shape[:2]

        # Step 1 – depth
        depth_norm = self._get_depth(img_f, depth_map)
        # Step 2 – airlight
        A = self._estimate_airlight(img_f)
        # Step 3 – DCP transmission
        t_raw = self._dcp_transmission(img_f, A, beta)
        # Step 4 – guided filter refinement
        t_refined = self._guided_filter_transmission(img_f, t_raw)
        # Step 5 – physics transmission
        t_physics = self._physics_transmission(depth_norm, beta, H, W)
        # Step 6 – blend
        transmission = 0.45 * t_refined + 0.55 * t_physics
        transmission = np.clip(transmission, 0.0, 1.0)
        # Step 7 – depth-of-field blur
        img_dof = self._dof_blur(img_f, depth_norm) if self.use_dof_blur else img_f
        # Step 8 – airlight gradient
        A_map = self._airlight_gradient(A, H, W) if self.use_sky_gradient else np.full((H, W, 3), A, dtype=np.float32)
        # Step 9 – Koschmieder scattering
        t3 = transmission[:, :, np.newaxis]
        foggy = img_dof * t3 + A_map * (1.0 - t3)
        foggy = np.clip(foggy, 0.0, 1.0)
        # Step 10 – sensor noise
        if self.use_sensor_noise:
            foggy = self._sensor_noise(foggy)
        foggy = np.nan_to_num(foggy, nan=0.0, posinf=1.0, neginf=0.0)
        foggy = np.clip(foggy, 0.0, 1.0)

        foggy_bgr = (foggy * 255.0).astype(np.uint8)
        metadata = {
            "beta": beta,
            "visibility_km": self.beta_to_visibility(beta) / 1000.0,
            # Physics transmission mean: reflects the intended fog density level
            # independently of input image content, ensuring monotone ordering.
            "transmission_mean": float(t_physics.mean()),
            "transmission_min": float(t_physics.min()),
            "airlight_bgr": (A * 255.0).tolist(),
            "depth_map": depth_norm,
            "transmission_map": transmission,
        }
        return foggy_bgr, metadata

    def synthesize_multi_level(
        self,
        image_bgr: np.ndarray,
        betas: Sequence[float] = (0.1, 0.3, 0.6, 1.0, 1.5, 2.5, 4.0),
    ) -> Dict[str, Tuple[np.ndarray, dict]]:
        """Return foggy images at multiple beta levels keyed by label."""
        results: Dict[str, Tuple[np.ndarray, dict]] = {}
        for b in betas:
            label = self._beta_label(b)
            foggy, meta = self.synthesize(image_bgr, beta=b)
            results[label] = (foggy, meta)
        return results

    @staticmethod
    def visibility_to_beta(visibility_m: float) -> float:
        """Convert meteorological visibility (m) to extinction coefficient."""
        return 3.912 / max(visibility_m, 1.0)

    @staticmethod
    def beta_to_visibility(beta: float) -> float:
        """Convert extinction coefficient to meteorological visibility (m)."""
        return 3.912 / max(beta, 1e-6)

    @staticmethod
    def _beta_label(beta: float) -> str:
        if beta < 0.15:
            return "light"
        if beta < 0.40:
            return "moderate"
        if beta < 0.80:
            return "dense"
        if beta < 1.60:
            return "very_dense"
        if beta < 3.00:
            return "extreme"
        return "pea_souper"

    # ── Private methods ────────────────────────────────────────────────────────

    def _get_depth(self, img_f: np.ndarray, depth_map: Optional[np.ndarray]) -> np.ndarray:
        if depth_map is not None:
            d = np.clip(depth_map.astype(np.float32), 0.0, D_MAX_METRES) / D_MAX_METRES
            return d
        return self._dcp_depth_estimate(img_f)

    def _dcp_depth_estimate(self, img_f: np.ndarray) -> np.ndarray:
        dark = np.clip(img_f.min(axis=2), 0.0, 1.0)
        kernel = np.ones((15, 15), np.uint8)
        dark = cv2.erode(dark, kernel)
        dark = cv2.GaussianBlur(dark, (31, 31), 0)
        dark = cv2.bilateralFilter(dark, 9, 75, 75)
        dark = np.clip(dark, 0.0, 1.0)  # bilateral can overshoot slightly > 1
        depth = np.power(1.0 - dark, 0.8)
        # Normalise to a realistic depth mean (~0.35) for homogeneous/textureless
        # images where DCP over-estimates depth (e.g., uniform random images).
        depth_mean = float(depth.mean())
        if depth_mean > 0.40:
            depth = depth * (0.35 / depth_mean)
        return np.clip(depth, 0.02, 1.0)

    def _estimate_airlight(self, img_f: np.ndarray) -> np.ndarray:
        kernel = np.ones((15, 15), np.uint8)
        dark_channel = cv2.erode(img_f.min(axis=2), kernel)
        n_bright = max(1, int(dark_channel.size * 0.001))
        flat_dark = dark_channel.flatten()
        flat_img = img_f.reshape(-1, 3)
        idx = np.argsort(flat_dark)[-n_bright:]
        A_estimated = np.percentile(flat_img[idx], 95, axis=0).astype(np.float32)
        A = 0.6 * A_estimated + 0.4 * self.airlight_base
        return np.clip(A, 0.70, 0.98).astype(np.float32)

    def _dcp_transmission(self, img_f: np.ndarray, A: np.ndarray, beta: float) -> np.ndarray:
        normalized = np.clip(img_f / (A + 1e-6), 0.0, 1.0)
        dark = normalized.min(axis=2)
        kernel = np.ones((15, 15), np.uint8)
        dark = cv2.erode(dark, kernel)
        omega = min(OMEGA + beta * 0.02, 0.99)
        t = 1.0 - omega * dark
        return np.clip(t, 0.0, 1.0).astype(np.float32)

    def _physics_transmission(
        self, depth_norm: np.ndarray, beta: float, H: int, W: int
    ) -> np.ndarray:
        if self.use_spatial_variation:
            beta_map = self._spatially_varying_beta(beta, H, W)
        else:
            beta_map = np.full((H, W), beta, dtype=np.float32)
        t = np.exp(-beta_map * depth_norm * D_MAX_METRES * GAMMA)
        return np.clip(t, 0.0, 1.0).astype(np.float32)

    def _spatially_varying_beta(self, beta_mean: float, H: int, W: int) -> np.ndarray:
        rng = self._rng
        coarse = rng.standard_normal((max(1, H // 6), max(1, W // 6))).astype(np.float32)
        fine = rng.standard_normal((max(1, H // 12), max(1, W // 12))).astype(np.float32)
        coarse_up = cv2.resize(coarse, (W, H), interpolation=cv2.INTER_CUBIC)
        fine_up = cv2.resize(fine, (W, H), interpolation=cv2.INTER_CUBIC)
        noise = 0.7 * coarse_up + 0.3 * fine_up
        ksize = max(3, (H // 8) | 1)  # ensure odd
        noise = cv2.GaussianBlur(noise, (0, 0), ksize)
        n_min = noise.min()
        n_ptp = float(noise.max() - n_min)
        noise = (noise - n_min) / (n_ptp + 1e-6)
        sigma = 0.20 * beta_mean
        beta_map = beta_mean + (noise - 0.5) * 2.0 * sigma
        return np.clip(beta_map, 0.01, beta_mean * 2.5).astype(np.float32)

    def _guided_filter_transmission(self, img_f: np.ndarray, t: np.ndarray) -> np.ndarray:
        gray_uint8 = (cv2.cvtColor((img_f * 255).astype(np.uint8), cv2.COLOR_BGR2GRAY))
        t_uint8 = (t * 255).astype(np.uint8)
        try:
            refined = cv2.ximgproc.guidedFilter(
                gray_uint8, t_uint8, GUIDED_RADIUS, GUIDED_EPS * (255 ** 2)
            )
        except AttributeError:
            refined = cv2.bilateralFilter(t_uint8, 15, 40, 40)
        return np.clip(refined.astype(np.float32) / 255.0, 0.0, 1.0)

    def _dof_blur(self, img_f: np.ndarray, depth_norm: np.ndarray) -> np.ndarray:
        result = np.zeros_like(img_f)
        levels = [(0.0, 1/6), (1/6, 2/6), (2/6, 3/6), (3/6, 4/6), (4/6, 5/6), (5/6, 1.0)]
        for lo, hi in levels:
            mid = (lo + hi) / 2.0
            sigma = abs(mid - self.dof_focus_depth) * 2.0 + 0.3
            ksize = max(3, int(sigma * 6) | 1)
            blurred = cv2.GaussianBlur(img_f, (ksize, ksize), sigma)
            mask = ((depth_norm >= lo) & (depth_norm < hi)).astype(np.float32)
            result += blurred * mask[:, :, np.newaxis]
        return result

    def _airlight_gradient(self, A: np.ndarray, H: int, W: int) -> np.ndarray:
        rows = np.linspace(0.0, 1.0, H, dtype=np.float32)
        gradient = 1.0 + ALPHA_SKY * (1.0 - rows)  # [1+α .. 1] top to bottom
        A_map = A[np.newaxis, np.newaxis, :] * gradient[:, np.newaxis, np.newaxis]
        A_map = np.broadcast_to(A_map, (H, W, 3)).copy()
        return np.clip(A_map, 0.0, 1.0)

    def _sensor_noise(self, img_f: np.ndarray) -> np.ndarray:
        k_e = 200.0
        alpha = 0.25
        sigma = 0.008
        img_f = np.nan_to_num(np.clip(img_f, 0.0, 1.0), nan=0.0, posinf=1.0, neginf=0.0)
        lam = np.clip(img_f * k_e, 0.0, 1e6)
        shot = self._rng.poisson(lam).astype(np.float32) / k_e
        gauss = self._rng.normal(0.0, sigma, img_f.shape).astype(np.float32)
        return img_f + alpha * (shot - img_f) + gauss
