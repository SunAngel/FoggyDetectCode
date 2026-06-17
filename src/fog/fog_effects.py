"""10-Effect Photorealistic Fog Engine — standalone model.

Each of the 10 pipeline effects can be toggled independently.
The engine returns intermediate images from every step so the
contribution of each effect can be visualised.

Pipeline (in canonical order):
    Effect 1  — Depth Estimation        : DCP-based scene depth recovery
    Effect 2  — Airlight Estimation     : Atmospheric light colour
    Effect 3  — DCP Transmission        : Dark Channel Prior transmission
    Effect 4  — Guided Filter Refine    : Edge-preserving smoothing
    Effect 5  — Physics Transmission    : Beer-Lambert exponential decay
    Effect 6  — Transmission Blend      : Fuse DCP + physics maps
    Effect 7  — Depth-of-Field Blur     : Distance-based lens blur
    Effect 8  — Airlight Gradient       : Sky-to-ground luminance ramp
    Effect 9  — Koschmieder Scattering  : Final fog compositing
    Effect 10 — Sensor Noise            : Poisson + Gaussian camera noise
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


# ── Effect metadata ────────────────────────────────────────────────────────────

EFFECT_CATALOG: List[Dict] = [
    {
        "id": 1,
        "key": "depth",
        "name": "Depth Estimation",
        "short": "Scene depth via DCP",
        "description": (
            "Estimates per-pixel scene depth using the Dark Channel Prior. "
            "The dark channel captures the minimum colour across RGB channels "
            "in a local patch; objects far away tend to have a brighter dark "
            "channel due to atmospheric scattering. Depth drives how much fog "
            "is applied per pixel."
        ),
        "physics": "dark_channel = min_c min_{y∈Ω(x)} J^c(y)",
        "visual_output": "depth_map",
        "default_on": True,
    },
    {
        "id": 2,
        "key": "airlight",
        "name": "Airlight Estimation",
        "short": "Atmospheric light colour",
        "description": (
            "Estimates the colour of atmospheric light A from the top-0.1% "
            "brightest pixels in the dark channel. A blends an image-derived "
            "estimate with a fixed bluish-white prior (220,225,230) to "
            "produce realistic fog white even for unusual scenes."
        ),
        "physics": "A = 0.6 · A_dcp + 0.4 · A_prior,  A ∈ [0.70, 0.98]",
        "visual_output": "airlight_swatch",
        "default_on": True,
    },
    {
        "id": 3,
        "key": "dcp_transmission",
        "name": "DCP Transmission",
        "short": "Dark channel transmission map",
        "description": (
            "Computes a pixel-level transmission map using the Dark Channel "
            "Prior. Each pixel's transmission t(x) represents the fraction of "
            "scene light that reaches the camera; lower transmission = more fog."
        ),
        "physics": "t_dcp(x) = 1 - ω · min_c min_{y∈Ω(x)}(J^c(y)/A^c),  ω=0.95",
        "visual_output": "transmission_dcp",
        "default_on": True,
    },
    {
        "id": 4,
        "key": "guided_filter",
        "name": "Guided Filter Refinement",
        "short": "Edge-preserving transmission smoothing",
        "description": (
            "Refines the raw DCP transmission with a guided (joint bilateral) "
            "filter guided by the input image. This preserves sharp edges at "
            "object boundaries so fog does not bleed across depth discontinuities."
        ),
        "physics": "t_refined = GuidedFilter(I_gray, t_dcp, r=60, ε=1×10⁻³)",
        "visual_output": "transmission_refined",
        "default_on": True,
    },
    {
        "id": 5,
        "key": "physics_transmission",
        "name": "Physics Transmission",
        "short": "Beer-Lambert exponential decay",
        "description": (
            "Computes a physically-grounded transmission map using the "
            "Beer-Lambert law and spatially-varying extinction coefficient β. "
            "Random coarse+fine noise fields create natural fog inhomogeneity."
        ),
        "physics": "t_phys(x) = exp(−β(x) · d(x) · D_max · γ),  γ=0.10, D_max=80 m",
        "visual_output": "transmission_physics",
        "default_on": True,
    },
    {
        "id": 6,
        "key": "transmission_blend",
        "name": "Transmission Blend",
        "short": "Fuse DCP + physics maps",
        "description": (
            "Blends the DCP-refined and physics-based transmission maps: "
            "45% DCP (content-aware, edge-sharp) and 55% physics (density "
            "control, spatially varying). This combines the strengths of "
            "both approaches."
        ),
        "physics": "t = 0.45 · t_refined + 0.55 · t_phys",
        "visual_output": "transmission_blended",
        "default_on": True,
    },
    {
        "id": 7,
        "key": "dof_blur",
        "name": "Depth-of-Field Blur",
        "short": "Distance-based lens blur",
        "description": (
            "Simulates camera depth-of-field: pixels near the focus plane "
            "(depth ≈ 0.3) stay sharp; distant pixels receive progressively "
            "stronger Gaussian blur. This mimics how a real camera behaves "
            "when photographing a foggy scene."
        ),
        "physics": "σ_blur(d) = |d − d_focus| × 2 + 0.3,  d_focus = 0.3",
        "visual_output": "dof_image",
        "default_on": True,
    },
    {
        "id": 8,
        "key": "airlight_gradient",
        "name": "Airlight Gradient",
        "short": "Sky-to-ground luminance ramp",
        "description": (
            "Applies a vertical luminance gradient to the atmospheric light "
            "map: the sky region (top) is slightly brighter than ground "
            "level. This mimics real-world scattering where the sun "
            "illuminates fog from above."
        ),
        "physics": "A_map(row) = A × (1 + α_sky × (1 − row/H)),  α_sky = 0.12",
        "visual_output": "airlight_map",
        "default_on": True,
    },
    {
        "id": 9,
        "key": "koschmieder",
        "name": "Koschmieder Scattering",
        "short": "Main fog compositing formula",
        "description": (
            "The core atmospheric scattering step: combines the (blurred) "
            "scene image with the airlight map using the blended transmission. "
            "This is the 1924 Koschmieder formula — the physical law behind "
            "all photorealistic fog rendering."
        ),
        "physics": "I(x) = J(x) · t(x) + A(x) · (1 − t(x))",
        "visual_output": "foggy_image",
        "default_on": True,
    },
    {
        "id": 10,
        "key": "sensor_noise",
        "name": "Sensor Noise",
        "short": "Poisson + Gaussian camera noise",
        "description": (
            "Adds realistic camera sensor noise: Poisson shot noise (photon "
            "arrival statistics, k_e=200 electrons) blended at 25% + "
            "additive Gaussian read noise (σ=0.008). Toggling this shows "
            "how much noise a camera sensor introduces in low-visibility fog."
        ),
        "physics": "I_noisy = I + 0.25·(Poisson(I·k_e)/k_e − I) + N(0, 0.008²)",
        "visual_output": "noisy_image",
        "default_on": True,
    },
]

# Quick lookup: key → metadata
EFFECTS_BY_KEY: Dict[str, Dict] = {e["key"]: e for e in EFFECT_CATALOG}


# ── Config ─────────────────────────────────────────────────────────────────────

@dataclass
class FogEffectConfig:
    """Which of the 10 effects to enable (all True by default)."""
    beta: float = 1.5
    airlight_color: Tuple[int, int, int] = (220, 225, 230)
    dof_focus_depth: float = 0.3
    depth: bool = True
    airlight: bool = True
    dcp_transmission: bool = True
    guided_filter: bool = True
    physics_transmission: bool = True
    transmission_blend: bool = True
    dof_blur: bool = True
    airlight_gradient: bool = True
    koschmieder: bool = True
    sensor_noise: bool = True
    return_intermediates: bool = True
    seed: Optional[int] = None


# ── Engine ─────────────────────────────────────────────────────────────────────

_D_MAX_METRES: float = 80.0
_GAMMA: float = 0.10
_OMEGA: float = 0.95
_GUIDED_RADIUS: int = 60
_GUIDED_EPS: float = 1e-3
_ALPHA_SKY: float = 0.12


class TenEffectFogEngine:
    """10-Effect Photorealistic Fog Engine.

    Each effect can be toggled individually; the engine returns the final
    foggy image plus intermediate visualisations from every enabled step.

    Usage::
        engine = TenEffectFogEngine()

        # Full pipeline
        result = engine.apply(img_bgr, beta=1.5)
        foggy     = result["final"]
        depth_vis = result["intermediates"]["depth_map"]   # colourised depth

        # Toggle individual effects
        cfg = FogEffectConfig(sensor_noise=False, dof_blur=False, beta=0.8)
        result = engine.apply(img_bgr, cfg=cfg)

        # Get effect catalogue (for API responses)
        info = TenEffectFogEngine.catalog()
    """

    def __init__(self) -> None:
        self._rng = np.random.default_rng()

    # ── Public API ─────────────────────────────────────────────────────────────

    @staticmethod
    def catalog() -> List[Dict]:
        """Return the full 10-effect catalogue (metadata only, no images)."""
        return EFFECT_CATALOG

    def apply(
        self,
        image_bgr: np.ndarray,
        beta: Optional[float] = None,
        cfg: Optional[FogEffectConfig] = None,
        effects_enabled: Optional[Dict[str, bool]] = None,
    ) -> Dict:
        """Apply the 10-effect pipeline to *image_bgr*.

        Parameters
        ----------
        image_bgr       : uint8 BGR input image
        beta            : fog extinction coefficient (overrides cfg.beta)
        cfg             : FogEffectConfig; defaults to all-on with beta=1.5
        effects_enabled : optional {key: bool} override (merged into cfg)

        Returns
        -------
        dict with keys:
            "final"           : uint8 BGR foggy image
            "elapsed_ms"      : total processing time
            "effects_applied" : list of effect keys that were enabled
            "metadata"        : physics metadata (beta, visibility_km, …)
            "intermediates"   : dict of uint8 BGR visualisation per effect
        """
        if cfg is None:
            cfg = FogEffectConfig()
        if beta is not None:
            cfg.beta = float(beta)
        if effects_enabled:
            for k, v in effects_enabled.items():
                if hasattr(cfg, k):
                    setattr(cfg, k, bool(v))
        if cfg.seed is not None:
            self._rng = np.random.default_rng(cfg.seed)

        t0 = time.perf_counter()
        img_f = image_bgr.astype(np.float32) / 255.0
        H, W = img_f.shape[:2]

        intermediates: Dict[str, np.ndarray] = {}
        effects_applied: List[str] = []

        airlight_base = np.array(
            [c / 255.0 for c in cfg.airlight_color[::-1]], dtype=np.float32
        )

        # ── Effect 1: Depth Estimation ─────────────────────────────────────
        if cfg.depth:
            depth_norm = self._effect1_depth(img_f)
            effects_applied.append("depth")
        else:
            depth_norm = np.full((H, W), 0.35, dtype=np.float32)

        if cfg.return_intermediates:
            intermediates["depth_map"] = self._colorise_depth(depth_norm)

        # ── Effect 2: Airlight Estimation ──────────────────────────────────
        if cfg.airlight:
            A = self._effect2_airlight(img_f, airlight_base)
            effects_applied.append("airlight")
        else:
            A = airlight_base.copy()

        if cfg.return_intermediates:
            intermediates["airlight_swatch"] = self._airlight_swatch(A, H, W)

        # ── Effect 3: DCP Transmission ─────────────────────────────────────
        if cfg.dcp_transmission:
            t_dcp = self._effect3_dcp_transmission(img_f, A, cfg.beta)
            effects_applied.append("dcp_transmission")
        else:
            t_dcp = np.ones((H, W), dtype=np.float32) * 0.8

        if cfg.return_intermediates:
            intermediates["transmission_dcp"] = self._colorise_transmission(t_dcp)

        # ── Effect 4: Guided Filter Refinement ─────────────────────────────
        if cfg.guided_filter:
            t_refined = self._effect4_guided_filter(img_f, t_dcp)
            effects_applied.append("guided_filter")
        else:
            t_refined = t_dcp.copy()

        if cfg.return_intermediates:
            intermediates["transmission_refined"] = self._colorise_transmission(t_refined)

        # ── Effect 5: Physics Transmission ─────────────────────────────────
        if cfg.physics_transmission:
            t_physics = self._effect5_physics(depth_norm, cfg.beta, H, W)
            effects_applied.append("physics_transmission")
        else:
            t_physics = t_refined.copy()

        if cfg.return_intermediates:
            intermediates["transmission_physics"] = self._colorise_transmission(t_physics)

        # ── Effect 6: Transmission Blend ───────────────────────────────────
        if cfg.transmission_blend:
            transmission = self._effect6_blend(t_refined, t_physics)
            effects_applied.append("transmission_blend")
        else:
            transmission = t_physics.copy()

        if cfg.return_intermediates:
            intermediates["transmission_blended"] = self._colorise_transmission(transmission)

        # ── Effect 7: Depth-of-Field Blur ──────────────────────────────────
        if cfg.dof_blur:
            img_work = self._effect7_dof(img_f, depth_norm, cfg.dof_focus_depth)
            effects_applied.append("dof_blur")
        else:
            img_work = img_f.copy()

        if cfg.return_intermediates:
            intermediates["dof_image"] = (np.clip(img_work, 0, 1) * 255).astype(np.uint8)

        # ── Effect 8: Airlight Gradient ────────────────────────────────────
        if cfg.airlight_gradient:
            A_map = self._effect8_airlight_gradient(A, H, W)
            effects_applied.append("airlight_gradient")
        else:
            A_map = np.full((H, W, 3), A, dtype=np.float32)

        if cfg.return_intermediates:
            intermediates["airlight_map"] = (np.clip(A_map, 0, 1) * 255).astype(np.uint8)

        # ── Effect 9: Koschmieder Scattering ───────────────────────────────
        if cfg.koschmieder:
            t3 = transmission[:, :, np.newaxis]
            foggy = img_work * t3 + A_map * (1.0 - t3)
            foggy = np.clip(foggy, 0.0, 1.0)
            effects_applied.append("koschmieder")
        else:
            foggy = img_work.copy()

        if cfg.return_intermediates:
            intermediates["foggy_image"] = (foggy * 255).astype(np.uint8)

        # ── Effect 10: Sensor Noise ────────────────────────────────────────
        if cfg.sensor_noise:
            foggy = self._effect10_noise(foggy)
            foggy = np.clip(foggy, 0.0, 1.0)
            effects_applied.append("sensor_noise")

        final = (foggy * 255).astype(np.uint8)
        if cfg.return_intermediates:
            intermediates["noisy_image"] = final.copy()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        visibility_km = 3.912 / max(cfg.beta, 1e-6) / 1000.0
        return {
            "final": final,
            "elapsed_ms": round(elapsed_ms, 2),
            "effects_applied": effects_applied,
            "metadata": {
                "beta": cfg.beta,
                "visibility_km": round(visibility_km, 3),
                "transmission_mean": round(float(transmission.mean()), 4),
                "transmission_min": round(float(transmission.min()), 4),
                "airlight_bgr": (A * 255.0).tolist(),
                "fog_label": _beta_label(cfg.beta),
            },
            "intermediates": intermediates,
        }

    def apply_single_effect(
        self,
        image_bgr: np.ndarray,
        effect_key: str,
        beta: float = 1.5,
    ) -> np.ndarray:
        """Run pipeline with only *effect_key* enabled (all others off).

        Returns the final image as uint8 BGR ndarray.
        """
        cfg = FogEffectConfig(
            beta=beta,
            depth=False, airlight=False, dcp_transmission=False,
            guided_filter=False, physics_transmission=False,
            transmission_blend=False, dof_blur=False,
            airlight_gradient=False, koschmieder=False,
            sensor_noise=False, return_intermediates=False,
        )
        # Enable only the requested effect plus koschmieder (needs a base image)
        if effect_key != "koschmieder":
            cfg.koschmieder = True
        if hasattr(cfg, effect_key):
            setattr(cfg, effect_key, True)
        return self.apply(image_bgr, cfg=cfg)["final"]

    def apply_cumulative(
        self,
        image_bgr: np.ndarray,
        beta: float = 1.5,
    ) -> List[Dict]:
        """Run the pipeline adding one effect at a time.

        Returns a list of 10 dicts, each with:
            {"effect_id", "effect_name", "image_bgr", "elapsed_ms"}
        """
        results = []
        keys = [e["key"] for e in EFFECT_CATALOG]
        cfg = FogEffectConfig(beta=beta, return_intermediates=False)
        # Disable all first
        for k in keys:
            setattr(cfg, k, False)

        for i, key in enumerate(keys):
            setattr(cfg, key, True)
            out = self.apply(image_bgr, cfg=cfg)
            results.append({
                "effect_id": i + 1,
                "effect_key": key,
                "effect_name": EFFECTS_BY_KEY[key]["name"],
                "image": out["final"],
                "elapsed_ms": out["elapsed_ms"],
            })
        return results

    # ── Effect implementations ─────────────────────────────────────────────────

    def _effect1_depth(self, img_f: np.ndarray) -> np.ndarray:
        dark = img_f.min(axis=2)
        kernel = np.ones((15, 15), np.uint8)
        dark = cv2.erode(dark, kernel)
        dark = cv2.GaussianBlur(dark, (31, 31), 0)
        dark = cv2.bilateralFilter(dark, 9, 75, 75)
        depth = np.power(1.0 - dark, 0.8)
        depth_mean = float(depth.mean())
        if depth_mean > 0.40:
            depth = depth * (0.35 / depth_mean)
        return np.clip(depth, 0.02, 1.0)

    def _effect2_airlight(
        self, img_f: np.ndarray, airlight_base: np.ndarray
    ) -> np.ndarray:
        kernel = np.ones((15, 15), np.uint8)
        dark = cv2.erode(img_f.min(axis=2), kernel)
        n_bright = max(1, int(dark.size * 0.001))
        idx = np.argsort(dark.flatten())[-n_bright:]
        A_est = np.percentile(img_f.reshape(-1, 3)[idx], 95, axis=0).astype(np.float32)
        A = 0.6 * A_est + 0.4 * airlight_base
        return np.clip(A, 0.70, 0.98).astype(np.float32)

    def _effect3_dcp_transmission(
        self, img_f: np.ndarray, A: np.ndarray, beta: float
    ) -> np.ndarray:
        normalized = np.clip(img_f / (A + 1e-6), 0.0, 1.0)
        dark = normalized.min(axis=2)
        kernel = np.ones((15, 15), np.uint8)
        dark = cv2.erode(dark, kernel)
        omega = min(_OMEGA + beta * 0.02, 0.99)
        t = 1.0 - omega * dark
        return np.clip(t, 0.0, 1.0).astype(np.float32)

    def _effect4_guided_filter(
        self, img_f: np.ndarray, t: np.ndarray
    ) -> np.ndarray:
        gray = cv2.cvtColor((img_f * 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
        t_u8 = (t * 255).astype(np.uint8)
        try:
            refined = cv2.ximgproc.guidedFilter(
                gray, t_u8, _GUIDED_RADIUS, _GUIDED_EPS * (255 ** 2)
            )
        except AttributeError:
            refined = cv2.bilateralFilter(t_u8, 15, 40, 40)
        return np.clip(refined.astype(np.float32) / 255.0, 0.0, 1.0)

    def _effect5_physics(
        self, depth_norm: np.ndarray, beta: float, H: int, W: int
    ) -> np.ndarray:
        rng = self._rng
        coarse = rng.standard_normal((max(1, H // 6), max(1, W // 6))).astype(np.float32)
        fine   = rng.standard_normal((max(1, H // 12), max(1, W // 12))).astype(np.float32)
        coarse_up = cv2.resize(coarse, (W, H), interpolation=cv2.INTER_CUBIC)
        fine_up   = cv2.resize(fine, (W, H), interpolation=cv2.INTER_CUBIC)
        noise = 0.7 * coarse_up + 0.3 * fine_up
        ksize = max(3, (H // 8) | 1)
        noise = cv2.GaussianBlur(noise, (0, 0), ksize)
        n_min = noise.min()
        n_ptp = float(noise.max() - n_min)
        noise = (noise - n_min) / (n_ptp + 1e-6)
        sigma = 0.20 * beta
        beta_map = beta + (noise - 0.5) * 2.0 * sigma
        beta_map = np.clip(beta_map, 0.01, beta * 2.5)
        t = np.exp(-beta_map * depth_norm * _D_MAX_METRES * _GAMMA)
        return np.clip(t, 0.0, 1.0).astype(np.float32)

    def _effect6_blend(
        self, t_refined: np.ndarray, t_physics: np.ndarray
    ) -> np.ndarray:
        return np.clip(0.45 * t_refined + 0.55 * t_physics, 0.0, 1.0).astype(np.float32)

    def _effect7_dof(
        self, img_f: np.ndarray, depth_norm: np.ndarray, focus: float
    ) -> np.ndarray:
        result = np.zeros_like(img_f)
        levels = [(i / 6, (i + 1) / 6) for i in range(6)]
        for lo, hi in levels:
            mid = (lo + hi) / 2.0
            sigma = abs(mid - focus) * 2.0 + 0.3
            ksize = max(3, int(sigma * 6) | 1)
            blurred = cv2.GaussianBlur(img_f, (ksize, ksize), sigma)
            mask = ((depth_norm >= lo) & (depth_norm < hi)).astype(np.float32)
            result += blurred * mask[:, :, np.newaxis]
        return result

    def _effect8_airlight_gradient(
        self, A: np.ndarray, H: int, W: int
    ) -> np.ndarray:
        rows = np.linspace(0.0, 1.0, H, dtype=np.float32)
        gradient = 1.0 + _ALPHA_SKY * (1.0 - rows)
        A_map = A[np.newaxis, np.newaxis, :] * gradient[:, np.newaxis, np.newaxis]
        A_map = np.broadcast_to(A_map, (H, W, 3)).copy()
        return np.clip(A_map, 0.0, 1.0)

    def _effect10_noise(self, img_f: np.ndarray) -> np.ndarray:
        k_e, alpha, sigma = 200, 0.25, 0.008
        shot  = self._rng.poisson(np.clip(img_f * k_e, 0, None)).astype(np.float32) / k_e
        gauss = self._rng.normal(0.0, sigma, img_f.shape).astype(np.float32)
        return img_f + alpha * (shot - img_f) + gauss

    # ── Visualisation helpers ──────────────────────────────────────────────────

    @staticmethod
    def _colorise_depth(depth: np.ndarray) -> np.ndarray:
        d_u8 = (np.clip(depth, 0, 1) * 255).astype(np.uint8)
        return cv2.applyColorMap(d_u8, cv2.COLORMAP_MAGMA)

    @staticmethod
    def _colorise_transmission(t: np.ndarray) -> np.ndarray:
        t_u8 = (np.clip(t, 0, 1) * 255).astype(np.uint8)
        return cv2.applyColorMap(t_u8, cv2.COLORMAP_COOL)

    @staticmethod
    def _airlight_swatch(A: np.ndarray, H: int, W: int) -> np.ndarray:
        swatch = np.full((H, W, 3), (A * 255).astype(np.uint8), dtype=np.uint8)
        return swatch


# ── Helpers ────────────────────────────────────────────────────────────────────

def _beta_label(beta: float) -> str:
    if beta < 0.15:  return "Light Haze"
    if beta < 0.40:  return "Moderate Fog"
    if beta < 0.80:  return "Dense Fog"
    if beta < 1.60:  return "Very Dense"
    if beta < 3.00:  return "Extreme"
    return "Pea Souper"
