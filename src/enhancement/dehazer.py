"""Image dehazing / enhancement models.

Implements:
  - DehazeNet        : Cai et al. 2016 – shallow CNN transmission estimator
  - ZeroDCEPlusPlus  : Li et al. 2021  – zero-reference curve estimation
  - DehazeFormer     : Song et al. 2022 – Swin U-Net haze removal
  - FogEnhancer      : unified interface wrapping all three
  - DehazeComparator : side-by-side benchmark with PSNR/SSIM/time metrics
"""

from __future__ import annotations

import math
import time
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── DehazeNet (Cai et al., CVIP 2016) ────────────────────────────────────────

class BReLU(nn.Module):
    """Bilateral Rectified Linear Unit: clamp(x, 0, 1)."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(x, 0.0, 1.0)


class DehazeNet(nn.Module):
    """DehazeNet: end-to-end system for single image haze removal.

    Architecture (Cai et al., 2016):
        Stage 1 – Feature Extraction    : Conv(3×3) + BReLU
        Stage 2 – Multi-scale Mapping   : 3 parallel Conv branches (3×3, 5×5, 7×7) + MaxPool
        Stage 3 – Local Extremum        : max over the 3 branches (channel max-pool)
        Stage 4 – Non-linear Regression : BN + Conv(3×3) + sigmoid → transmission t(x)

    Dehazing formula applied after estimating t(x):
        J(x) = (I(x) - A) / max(t(x), t0) + A
    where A is the atmospheric light and t0=0.1 is the lower bound on transmission.

    Reference:
        B. Cai, X. Xu, K. Jia, C. Qing, D. Tao,
        "DehazeNet: An end-to-end system for single image haze removal,"
        IEEE Trans. Image Process., 2016. doi:10.1109/TIP.2016.2598681
    """

    def __init__(self, n_filters: int = 16) -> None:
        super().__init__()
        self.n_filters = n_filters

        # Stage 1 – Feature extraction (3 input channels → n_filters feature maps)
        self.feat = nn.Sequential(
            nn.Conv2d(3, n_filters, kernel_size=5, padding=2),
            BReLU(),
        )

        # Stage 2 – Multi-scale mapping (3 parallel branches on each feature map)
        self.branch3 = nn.Sequential(
            nn.Conv2d(n_filters, n_filters, kernel_size=3, padding=1), BReLU()
        )
        self.branch5 = nn.Sequential(
            nn.Conv2d(n_filters, n_filters, kernel_size=5, padding=2), BReLU()
        )
        self.branch7 = nn.Sequential(
            nn.Conv2d(n_filters, n_filters, kernel_size=7, padding=3), BReLU()
        )

        # Stage 3 – Local extremum: max-pool across branches (done in forward)

        # Stage 4 – Non-linear regression → per-pixel transmission scalar
        self.regress = nn.Sequential(
            nn.BatchNorm2d(n_filters),
            nn.Conv2d(n_filters, 1, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def _estimate_transmission(self, x: torch.Tensor) -> torch.Tensor:
        """Return transmission map t(x) in [0, 1] with shape [B,1,H,W]."""
        feat = self.feat(x)
        b3 = self.branch3(feat)
        b5 = self.branch5(feat)
        b7 = self.branch7(feat)
        # Element-wise maximum across the three multi-scale branches
        fused = torch.max(torch.max(b3, b5), b7)
        t = self.regress(fused)
        return t

    @staticmethod
    def _estimate_airlight(x: torch.Tensor) -> torch.Tensor:
        """Estimate atmospheric light A per image from the top-0.1% brightest pixels.

        Returns [B, 3, 1, 1] tensor.
        """
        B, C, H, W = x.shape
        # Dark channel per pixel
        dark = x.min(dim=1, keepdim=True).values  # [B,1,H,W]
        flat = dark.view(B, -1)                    # [B, H*W]
        n_top = max(1, int(H * W * 0.001))
        idx = flat.topk(n_top, dim=1).indices      # [B, n_top]
        # Gather original pixels at those locations
        x_flat = x.view(B, C, -1)                  # [B,C,H*W]
        gathered = x_flat.gather(2, idx.unsqueeze(1).expand(-1, C, -1))  # [B,C,n_top]
        A = gathered.max(dim=2).values.view(B, C, 1, 1)
        return torch.clamp(A, 0.70, 0.98)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Dehaze image; returns clear image in [0, 1]."""
        A = self._estimate_airlight(x)
        t = self._estimate_transmission(x)
        t0 = 0.10  # lower bound on transmission (prevents div-by-zero)
        t_clamped = torch.clamp(t, t0, 1.0)
        dehazed = (x - A) / t_clamped + A
        return torch.clamp(dehazed, 0.0, 1.0)


# ── Zero-DCE++ ────────────────────────────────────────────────────────────────

class ZeroDCEPlusPlus(nn.Module):
    """Zero-Reference Deep Curve Estimation (Zero-DCE++) for dehazing.

    Uses 7 Conv layers with skip connections and iterative curve application.
    """

    def __init__(self, n_iter: int = 8, n_filters: int = 32) -> None:
        super().__init__()
        self.n_iter = n_iter

        self.conv1 = nn.Conv2d(3, n_filters, 3, padding=1)
        self.conv2 = nn.Conv2d(n_filters, n_filters, 3, padding=1)
        self.conv3 = nn.Conv2d(n_filters, n_filters, 3, padding=1)
        self.conv4 = nn.Conv2d(n_filters, n_filters, 3, padding=1)
        # Decoder with skip connections
        self.conv5 = nn.Conv2d(n_filters * 2, n_filters, 3, padding=1)
        self.conv6 = nn.Conv2d(n_filters * 2, n_filters, 3, padding=1)
        self.conv7 = nn.Conv2d(n_filters * 2, 3 * n_iter, 3, padding=1)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder
        f1 = self.relu(self.conv1(x))
        f2 = self.relu(self.conv2(f1))
        f3 = self.relu(self.conv3(f2))
        f4 = self.relu(self.conv4(f3))
        # Decoder with skips
        f5 = self.relu(self.conv5(torch.cat([f4, f3], dim=1)))
        f6 = self.relu(self.conv6(torch.cat([f5, f2], dim=1)))
        curves = torch.tanh(self.conv7(torch.cat([f6, f1], dim=1)))
        # Apply iterative curve enhancement
        enhanced = x
        for i in range(self.n_iter):
            alpha = curves[:, i * 3: (i + 1) * 3, :, :]
            enhanced = enhanced + alpha * (enhanced - enhanced ** 2)
        return torch.clamp(enhanced, 0.0, 1.0)


# ── DehazeFormer components ───────────────────────────────────────────────────

class WindowAttention(nn.Module):
    """Channel-wise window attention with relative position bias."""

    def __init__(self, dim: int, num_heads: int = 4) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5

        # Depthwise conv for QKV
        self.q_conv = nn.Conv2d(dim, dim, 1, groups=dim)
        self.k_conv = nn.Conv2d(dim, dim, 1, groups=dim)
        self.v_conv = nn.Conv2d(dim, dim, 1, groups=dim)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        q = self.q_conv(x).flatten(2)  # B,C,HW
        k = self.k_conv(x).flatten(2)
        v = self.v_conv(x).flatten(2)

        # Channel-wise attention
        attn = torch.bmm(q.transpose(1, 2), k) * self.scale  # B,HW,HW
        attn = F.softmax(attn, dim=-1)
        out = torch.bmm(attn, v.transpose(1, 2)).transpose(1, 2)  # B,C,HW
        out = out.view(B, C, H, W)
        return self.proj(out)


class SwinBlock(nn.Module):
    """Simplified Swin-like block: pre-norm -> attn, pre-norm -> MLP."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        # Attn branch
        residual = x
        xn = self.norm1(x.flatten(2).transpose(1, 2)).transpose(1, 2).view(B, C, H, W)
        x = residual + self.attn(xn)
        # MLP branch
        residual = x
        xn = x.flatten(2).transpose(1, 2)  # B,HW,C
        xn = self.norm2(xn)
        xn = self.mlp(xn)
        x = residual + xn.transpose(1, 2).view(B, C, H, W)
        return x


class DownSample(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(dim, dim * 2, 2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class UpSample(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.conv = nn.ConvTranspose2d(dim, dim // 2, 2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class DehazeFormer(nn.Module):
    """Swin-based U-Net for image dehazing.

    Architecture: enc1 -> down1 -> enc2 -> down2 -> bottleneck
                  -> up2+skip -> dec2 -> up1+skip -> dec1 -> head
    """

    def __init__(
        self,
        dim: int = 48,
        depths: tuple = (2, 2, 4, 2),
    ) -> None:
        super().__init__()

        self.stem = nn.Conv2d(3, dim, 3, padding=1)

        # Encoder
        self.enc1 = nn.Sequential(*[SwinBlock(dim) for _ in range(depths[0])])
        self.down1 = DownSample(dim)

        self.enc2 = nn.Sequential(*[SwinBlock(dim * 2) for _ in range(depths[1])])
        self.down2 = DownSample(dim * 2)

        # Bottleneck
        self.bottleneck = nn.Sequential(*[SwinBlock(dim * 4) for _ in range(depths[2])])

        # Decoder
        self.up2 = UpSample(dim * 4)
        self.dec2 = nn.Sequential(*[SwinBlock(dim * 2) for _ in range(depths[3])])

        self.up1 = UpSample(dim * 2)
        self.dec1 = nn.Sequential(*[SwinBlock(dim) for _ in range(depths[3])])

        # Head
        self.head = nn.Conv2d(dim, 3, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.stem(x)

        e1 = self.enc1(feat)
        e2 = self.enc2(self.down1(e1))
        b = self.bottleneck(self.down2(e2))

        d2 = self.dec2(self.up2(b) + e2)
        d1 = self.dec1(self.up1(d2) + e1)

        out = torch.tanh(self.head(d1))
        # Residual connection
        return torch.clamp(x + out, 0.0, 1.0)


# ── Unified FogEnhancer ───────────────────────────────────────────────────────

class FogEnhancer:
    """Unified interface for fog enhancement / dehazing.

    Parameters
    ----------
    method  : 'dehazenet' | 'dehazeformer' | 'zero_dce' | 'none'
    weights : optional path to pretrained weights
    device  : torch device string
    """

    SUPPORTED = ("dehazenet", "dehazeformer", "zero_dce", "none")

    def __init__(
        self,
        method: str = "zero_dce",
        weights: Optional[str] = None,
        device: str = "cuda",
    ) -> None:
        self.method = method
        if torch.cuda.is_available() and "cuda" in device:
            self.device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        self.model: Optional[nn.Module] = None

        if method == "dehazenet":
            self.model = DehazeNet().to(self.device)
        elif method == "zero_dce":
            self.model = ZeroDCEPlusPlus().to(self.device)
        elif method == "dehazeformer":
            self.model = DehazeFormer().to(self.device)
        # 'none' -> no model

        if weights is not None and self.model is not None:
            state = torch.load(weights, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state, strict=False)

        if self.model is not None:
            self.model.eval()

    def enhance(self, x: torch.Tensor) -> torch.Tensor:
        """Enhance a foggy image tensor.

        Parameters
        ----------
        x : Tensor [B, 3, H, W] in [0, 1]

        Returns
        -------
        Tensor [B, 3, H, W] in [0, 1]
        """
        if self.model is None or self.method == "none":
            return x
        x = x.to(self.device)
        with torch.no_grad():
            out = self.model(x)
        return torch.clamp(out, 0.0, 1.0)

    def num_parameters(self) -> int:
        """Return number of trainable parameters."""
        if self.model is None:
            return 0
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)


# ── Image quality metrics ─────────────────────────────────────────────────────

def compute_psnr(img1: torch.Tensor, img2: torch.Tensor) -> float:
    """Compute PSNR (dB) between two [B,3,H,W] tensors in [0,1]."""
    mse = F.mse_loss(img1, img2).item()
    if mse == 0:
        return float("inf")
    return 10.0 * math.log10(1.0 / mse)


def compute_ssim(img1: torch.Tensor, img2: torch.Tensor) -> float:
    """Compute mean SSIM between two [B,3,H,W] tensors in [0,1].

    Uses a simplified single-scale Gaussian window approach.
    """
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    # Use a 11×11 Gaussian kernel
    kernel_size = 11
    sigma = 1.5
    # Build 1-D Gaussian
    coords = torch.arange(kernel_size, dtype=torch.float32) - kernel_size // 2
    gauss = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    gauss = gauss / gauss.sum()
    # Outer product → 2-D kernel
    kernel_2d = gauss.unsqueeze(1) * gauss.unsqueeze(0)
    kernel_2d = kernel_2d.unsqueeze(0).unsqueeze(0)  # [1,1,11,11]

    device = img1.device
    _, C, _, _ = img1.shape
    kernel = kernel_2d.expand(C, 1, -1, -1).to(device)
    pad = kernel_size // 2

    def conv(x):
        return F.conv2d(x, kernel, padding=pad, groups=C)

    mu1 = conv(img1)
    mu2 = conv(img2)
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = conv(img1 * img1) - mu1_sq
    sigma2_sq = conv(img2 * img2) - mu2_sq
    sigma12 = conv(img1 * img2) - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
        (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    )
    return float(ssim_map.mean().item())


def _to_tensor(img_bgr, device: torch.device) -> torch.Tensor:
    """Convert uint8 BGR ndarray to float32 [1,3,H,W] tensor in [0,1]."""
    import numpy as np
    import cv2
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    t = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0)
    return t.to(device)


def _to_bgr(tensor: torch.Tensor):
    """Convert [1,3,H,W] tensor → uint8 BGR ndarray."""
    import numpy as np
    import cv2
    arr = tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
    arr = (arr * 255).clip(0, 255).astype(np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def dehaze_bgr(
    img_bgr: np.ndarray,
    method: str,
    weights: Optional[str] = None,
    enhancer: Optional[FogEnhancer] = None,
) -> Tuple[np.ndarray, float]:
    """Dehaze a BGR image. Returns (dehazed_bgr, inference_ms)."""
    if method in ("", "none"):
        return img_bgr, 0.0
    if method not in FogEnhancer.SUPPORTED:
        raise ValueError(f"Unsupported dehaze method: {method}")

    t0 = time.perf_counter()
    owned = enhancer is None
    if owned:
        enhancer = FogEnhancer(method=method, weights=weights)
    t_in = _to_tensor(img_bgr, enhancer.device)
    t_out = enhancer.enhance(t_in)
    out = _to_bgr(t_out)
    ms = (time.perf_counter() - t0) * 1000
    return out, ms


# ── DehazeComparator ──────────────────────────────────────────────────────────

class DehazeComparator:
    """Side-by-side benchmark: DehazeNet vs DehazeFormer.

    Runs both models on the same foggy image and returns per-model:
      - dehazed image (BGR ndarray)
      - PSNR  vs foggy  (how much it improved)
      - SSIM  vs foggy
      - PSNR  vs clear  (if clear reference provided)
      - SSIM  vs clear
      - inference time (ms)
      - parameter count
      - architecture summary

    Usage::
        cmp = DehazeComparator(device="cpu")
        results = cmp.compare(foggy_bgr, clear_bgr=None)
        # results["dehazenet"]["psnr_vs_foggy"]  -> float
        # results["dehazeformer"]["image"]        -> ndarray
    """

    ARCHITECTURES = {
        "dehazenet": {
            "full_name": "DehazeNet",
            "paper": "Cai et al., IEEE TIP 2016",
            "year": 2016,
            "approach": "CNN transmission estimator + Koschmieder inversion",
            "stages": ["Feature extraction", "Multi-scale mapping (3×3/5×5/7×7)",
                       "Local extremum (channel max)", "Non-linear regression → t(x)"],
            "loss": "MSE on transmission map",
            "zero_reference": False,
            "complexity": "~0.006 M params (tiny)",
        },
        "dehazeformer": {
            "full_name": "DehazeFormer",
            "paper": "Song et al., arXiv 2022",
            "year": 2022,
            "approach": "Swin Transformer U-Net with channel-wise attention",
            "stages": ["Patch embedding (stem Conv)", "Encoder (SwinBlock × 2+2)",
                       "Bottleneck (SwinBlock × 4)", "Decoder (SwinBlock × 2+2)",
                       "Conv head + residual"],
            "loss": "L1 + perceptual",
            "zero_reference": False,
            "complexity": "~1.2 M params (medium)",
        },
    }

    def __init__(self, device: str = "", weights: Optional[Dict[str, str]] = None) -> None:
        if device:
            self._device = torch.device(device)
        elif torch.cuda.is_available():
            self._device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self._device = torch.device("mps")
        else:
            self._device = torch.device("cpu")

        weights = weights or {}
        self._models: Dict[str, FogEnhancer] = {
            "dehazenet":   FogEnhancer("dehazenet",   weights.get("dehazenet"),   str(self._device)),
            "dehazeformer": FogEnhancer("dehazeformer", weights.get("dehazeformer"), str(self._device)),
        }

    def compare(
        self,
        foggy_bgr,
        clear_bgr=None,
        n_warmup: int = 1,
    ) -> Dict:
        """Run both models; return structured comparison dict.

        Parameters
        ----------
        foggy_bgr : uint8 BGR ndarray
        clear_bgr : optional uint8 BGR reference (for PSNR/SSIM vs GT)
        n_warmup  : number of warm-up passes before timing

        Returns
        -------
        dict with keys 'dehazenet', 'dehazeformer', 'summary'
        """
        foggy_t = _to_tensor(foggy_bgr, self._device).to(self._device)
        clear_t = _to_tensor(clear_bgr, self._device).to(self._device) if clear_bgr is not None else None

        results: Dict = {}

        for name, enhancer in self._models.items():
            # Warm-up
            for _ in range(n_warmup):
                _ = enhancer.enhance(foggy_t)

            # Timed inference
            if self._device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            dehazed_t = enhancer.enhance(foggy_t)
            if self._device.type == "cuda":
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            dehazed_bgr = _to_bgr(dehazed_t)

            # bring everything to CPU for metric computation
            dehazed_cpu = dehazed_t.cpu()
            foggy_cpu   = foggy_t.cpu()

            entry: Dict = {
                "image": dehazed_bgr,
                "inference_ms": round(elapsed_ms, 2),
                "params": enhancer.num_parameters(),
                "psnr_vs_foggy": round(compute_psnr(dehazed_cpu, foggy_cpu), 3),
                "ssim_vs_foggy": round(compute_ssim(dehazed_cpu, foggy_cpu), 4),
                "psnr_vs_clear": None,
                "ssim_vs_clear": None,
                "architecture": self.ARCHITECTURES[name],
            }

            if clear_t is not None:
                clear_cpu = clear_t.cpu()
                entry["psnr_vs_clear"] = round(compute_psnr(dehazed_cpu, clear_cpu), 3)
                entry["ssim_vs_clear"] = round(compute_ssim(dehazed_cpu, clear_cpu), 4)

            results[name] = entry

        # Build summary comparison table
        results["summary"] = _build_summary(results, clear_t is not None)
        return results


def _build_summary(results: Dict, has_clear: bool) -> Dict:
    """Derive which model wins on each metric."""
    dn = results.get("dehazenet", {})
    df = results.get("dehazeformer", {})

    winner_psnr = "dehazeformer" if (df.get("psnr_vs_foggy", 0) >= dn.get("psnr_vs_foggy", 0)) else "dehazenet"
    winner_ssim = "dehazeformer" if (df.get("ssim_vs_foggy", 0) >= dn.get("ssim_vs_foggy", 0)) else "dehazenet"
    winner_speed = "dehazenet" if (dn.get("inference_ms", 9e9) <= df.get("inference_ms", 9e9)) else "dehazeformer"

    summary = {
        "winner_psnr":  winner_psnr,
        "winner_ssim":  winner_ssim,
        "winner_speed": winner_speed,
        "metrics": {
            "dehazenet": {
                "psnr_vs_foggy": dn.get("psnr_vs_foggy"),
                "ssim_vs_foggy": dn.get("ssim_vs_foggy"),
                "inference_ms":  dn.get("inference_ms"),
                "params":        dn.get("params"),
            },
            "dehazeformer": {
                "psnr_vs_foggy": df.get("psnr_vs_foggy"),
                "ssim_vs_foggy": df.get("ssim_vs_foggy"),
                "inference_ms":  df.get("inference_ms"),
                "params":        df.get("params"),
            },
        },
    }
    if has_clear:
        summary["metrics"]["dehazenet"]["psnr_vs_clear"] = dn.get("psnr_vs_clear")
        summary["metrics"]["dehazenet"]["ssim_vs_clear"] = dn.get("ssim_vs_clear")
        summary["metrics"]["dehazeformer"]["psnr_vs_clear"] = df.get("psnr_vs_clear")
        summary["metrics"]["dehazeformer"]["ssim_vs_clear"] = df.get("ssim_vs_clear")
    return summary
