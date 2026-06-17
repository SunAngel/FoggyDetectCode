"""Flask backend for FoggyDetect web demo."""

from __future__ import annotations

import base64
import io
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_file
from flask_cors import CORS
from PIL import Image

# Make src importable when running from project root
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

load_dotenv()

from src.enhancement.dehazer import DehazeComparator, dehaze_bgr
from src.fog.fog_effects import TenEffectFogEngine
from src.fog.photorealistic_fog import PhotorealisticFogEngine
from src.models.ensemble import FogDensityEstimator
from src.utils.demo_samples import discover_demo_samples
from src.utils.logging_utils import setup_logging

app = Flask(__name__, static_folder="web", static_url_path="")
CORS(app)

log = setup_logging(name="foggydetect.api")

_fog_engine    = PhotorealisticFogEngine()
_ten_effect    = TenEffectFogEngine()           # 10-effect standalone fog generator
_density_est   = FogDensityEstimator()
_comparator    = DehazeComparator()             # lazy: loads DehazeNet + DehazeFormer on first use

# Lazy-load YOLO only if weights are available
_yolo_model = None
_yolo_weights = os.environ.get("YOLO_WEIGHTS", "outputs/foggydetect_run/weights/best.pt")
_dehazenet_enhancer = None


def _get_dehazenet_enhancer():
    """Lazy-load DehazeNet for Path A: DehazeNet → YOLOv8."""
    global _dehazenet_enhancer
    if _dehazenet_enhancer is None:
        from src.enhancement.dehazer import FogEnhancer
        weights = os.environ.get("DEHAZENET_WEIGHTS")
        if weights and not Path(weights).exists():
            log.warning("DEHAZENET_WEIGHTS not found: %s — using untrained DehazeNet", weights)
            weights = None
        _dehazenet_enhancer = FogEnhancer(method="dehazenet", weights=weights)
        log.info("DehazeNet loaded (%s params)", f"{_dehazenet_enhancer.num_parameters():,}")
    return _dehazenet_enhancer


def _get_yolo():
    global _yolo_model
    if _yolo_model is None:
        if Path(_yolo_weights).exists():
            from src.models.yolo_wrapper import FoggyYOLO
            _yolo_model = FoggyYOLO(weights=_yolo_weights, num_classes=8)
            log.info("YOLOv8 model loaded from %s", _yolo_weights)
    return _yolo_model


def _decode_image(b64_or_file) -> np.ndarray:
    """Decode a base64 image string OR FileStorage to BGR ndarray."""
    if hasattr(b64_or_file, "read"):
        data = b64_or_file.read()
    else:
        header, encoded = b64_or_file.split(",", 1) if "," in b64_or_file else ("", b64_or_file)
        data = base64.b64decode(encoded)
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def _encode_image(img_bgr: np.ndarray) -> str:
    """Encode BGR ndarray to base64 JPEG string."""
    _, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Serve the web demo."""
    return app.send_static_file("index.html")


CLASS_NAMES = ["Car", "Pedestrian", "Cyclist", "Van", "Truck", "Cat", "Dog", "Deer"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def _resolve_data_image(stem: str, source: str = "raw", beta_tag: str = "beta_0p50") -> Path | None:
    """Resolve an image path inside project data/ only (no path traversal)."""
    if not stem or ".." in stem or "/" in stem or "\\" in stem:
        return None
    if source == "raw":
        base = ROOT / "data" / "raw" / "images"
    elif source == "foggy":
        base = ROOT / "data" / "foggy" / beta_tag / "images"
    else:
        return None
    for ext in IMG_EXTS:
        p = base / f"{stem}{ext}"
        if p.exists() and p.is_file():
            try:
                p.resolve().relative_to(ROOT.resolve())
            except ValueError:
                return None
            return p
    return None


def _discover_demo_samples() -> list[dict]:
    return discover_demo_samples(ROOT)


@app.route("/api/demo_samples", methods=["GET"])
def demo_samples():
    """List demo images from project data/ (one per class + one foggy)."""
    samples = _discover_demo_samples()
    return jsonify({
        "samples": samples,
        "count": len(samples),
        "data_root": str(ROOT / "data"),
        "hint": "Images come from data/raw/ and data/foggy/ in this project.",
    })


@app.route("/api/demo_image", methods=["GET"])
def demo_image():
    """Serve a demo image from project data/ by stem."""
    stem = request.args.get("stem", "")
    source = request.args.get("source", "raw")
    beta_tag = request.args.get("beta_tag", "beta_0p50")
    path = _resolve_data_image(stem, source, beta_tag)
    if path is None:
        return jsonify({"error": f"Image not found: {stem} ({source})"}), 404
    return send_file(path, mimetype="image/jpeg" if path.suffix.lower() in {".jpg", ".jpeg"} else "image/png")


@app.route("/api/health", methods=["GET"])
def health():
    """Health check."""
    return jsonify({"status": "ok", "model_loaded": _yolo_model is not None})


@app.route("/api/fog", methods=["POST"])
def synthesize_fog():
    """Apply fog synthesis to an uploaded image.

    Accepts multipart/form-data with:
      - image  : image file
      - beta   : float fog density (default 1.0)
      - seed   : optional int

    Returns JSON with foggy_image (base64), metadata.
    """
    t0 = time.time()
    if "image" not in request.files and "image" not in request.form:
        return jsonify({"error": "No image provided"}), 400

    try:
        if "image" in request.files:
            img = _decode_image(request.files["image"])
        else:
            img = _decode_image(request.form["image"])
    except Exception as exc:
        return jsonify({"error": f"Image decode failed: {exc}"}), 400

    if img is None:
        return jsonify({"error": "Could not decode image"}), 400

    beta = float(request.form.get("beta", 1.0))
    seed = request.form.get("seed")
    seed = int(seed) if seed else None

    foggy, meta = _fog_engine.synthesize(img, beta=beta, seed=seed)
    fog_info = _density_est.estimate(foggy)

    result = {
        "foggy_image": _encode_image(foggy),
        "original_size": [img.shape[1], img.shape[0]],
        "metadata": {
            "beta": meta["beta"],
            "visibility_km": round(meta["visibility_km"], 2),
            "transmission_mean": round(meta["transmission_mean"], 4),
            "transmission_min": round(meta["transmission_min"], 4),
            "airlight_bgr": meta["airlight_bgr"],
            "fog_density_label": fog_info["label"],
            "fog_score": round(fog_info["fog_score"], 4),
        },
        "elapsed_ms": round((time.time() - t0) * 1000, 1),
    }
    return jsonify(result)


@app.route("/api/detect", methods=["POST"])
def detect():
    """Run object detection on a (possibly foggy) image.

    Accepts multipart/form-data with:
      - image  : image file or base64
      - beta   : if > 0, apply fog first
      - conf   : confidence threshold (default 0.25)
      - dehaze : optional; set to "dehazenet" to run DehazeNet before YOLOv8

    Returns JSON with detections + annotated image.
    """
    t0 = time.time()
    yolo = _get_yolo()
    if yolo is None:
        return jsonify({
            "error": "No YOLOv8 weights found. Train a model first or set YOLO_WEIGHTS env var.",
            "hint": "python scripts/train.py --config configs/train.yaml",
        }), 503

    if "image" not in request.files and "image" not in request.form:
        return jsonify({"error": "No image provided"}), 400

    try:
        if "image" in request.files:
            img = _decode_image(request.files["image"])
        else:
            img = _decode_image(request.form["image"])
    except Exception as exc:
        return jsonify({"error": f"Image decode failed: {exc}"}), 400

    beta = float(request.form.get("beta", 0.0))
    conf = float(request.form.get("conf", 0.25))
    dehaze_on = str(request.form.get("dehaze", "none")).strip().lower() in (
        "1", "true", "yes", "dehazenet", "on",
    )
    display_img = img.copy()

    fog_meta = {}
    if beta > 0:
        display_img, fog_meta_raw = _fog_engine.synthesize(img, beta=beta)
        fog_meta = {
            "beta": fog_meta_raw["beta"],
            "visibility_km": round(fog_meta_raw["visibility_km"], 2),
            "transmission_mean": round(fog_meta_raw["transmission_mean"], 4),
        }

    # Path A (optional): DehazeNet → YOLOv8
    dehaze_meta = {}
    if dehaze_on:
        enhancer = _get_dehazenet_enhancer()
        dehazed_img, dehaze_ms = dehaze_bgr(
            display_img, method="dehazenet", enhancer=enhancer,
        )
        display_img = dehazed_img
        dehaze_meta = {
            "method": "dehazenet",
            "inference_ms": round(dehaze_ms, 2),
            "weights_loaded": bool(os.environ.get("DEHAZENET_WEIGHTS")),
        }

    fog_info = _density_est.estimate(display_img)
    preds = yolo.predict(display_img, conf=conf, save=False)

    detections = []
    annotated = display_img.copy()
    try:
        r = preds[0]
        CLASS_NAMES = {
            0: "Car", 1: "Pedestrian", 2: "Cyclist",
            3: "Van", 4: "Truck",
            5: "Cat", 6: "Dog", 7: "Deer",
        }
        COLORS = {
            # Vehicles / people (green-blue palette)
            "Car":        (0,   255,   0),
            "Pedestrian": (255, 128,   0),
            "Cyclist":    (0,   128, 255),
            "Van":        (128,   0, 255),
            "Truck":      (255,   0, 128),
            # Animals (warm-yellow palette)
            "Cat":        (0,   220, 255),   # cyan-yellow
            "Dog":        (30,  180,  30),   # green
            "Deer":       (0,   165, 255),   # orange
        }
        if r.boxes is not None:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                cls_id = int(box.cls[0])
                conf_val = float(box.conf[0])
                cls_name = CLASS_NAMES.get(cls_id, f"cls{cls_id}")
                color = COLORS.get(cls_name, (0, 255, 0))
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                label = f"{cls_name} {conf_val:.2f}"
                cv2.putText(annotated, label, (x1, max(y1 - 5, 0)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                detections.append({
                    "class": cls_name,
                    "class_id": cls_id,
                    "confidence": round(conf_val, 4),
                    "bbox": [x1, y1, x2, y2],
                })
    except Exception as exc:
        log.warning("Detection parsing error: %s", exc)

    return jsonify({
        "image": _encode_image(annotated),
        "detections": detections,
        "num_detections": len(detections),
        "fog_info": fog_info,
        "fog_meta": fog_meta,
        "dehaze_meta": dehaze_meta,
        "elapsed_ms": round((time.time() - t0) * 1000, 1),
    })


@app.route("/api/multi_fog", methods=["POST"])
def multi_fog():
    """Apply multiple fog levels and return a grid.

    Returns JSON with dict of {level: base64_image, metadata}.
    """
    if "image" not in request.files and "image" not in request.form:
        return jsonify({"error": "No image provided"}), 400

    try:
        if "image" in request.files:
            img = _decode_image(request.files["image"])
        else:
            img = _decode_image(request.form["image"])
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400

    betas_raw = request.form.get("betas", "0.1,0.5,1.0,2.0,4.0")
    betas = [float(b) for b in betas_raw.split(",")]

    results = {}
    for beta in betas:
        foggy, meta = _fog_engine.synthesize(img, beta=beta)
        results[f"beta_{beta:.1f}"] = {
            "image": _encode_image(foggy),
            "beta": beta,
            "visibility_km": round(meta["visibility_km"], 2),
            "transmission_mean": round(meta["transmission_mean"], 4),
            "label": PhotorealisticFogEngine._beta_label(beta),
        }

    return jsonify({"levels": results, "count": len(results)})


@app.route("/api/density", methods=["POST"])
def estimate_density():
    """Estimate fog density of an image."""
    if "image" not in request.files and "image" not in request.form:
        return jsonify({"error": "No image provided"}), 400
    try:
        if "image" in request.files:
            img = _decode_image(request.files["image"])
        else:
            img = _decode_image(request.form["image"])
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400

    result = _density_est.estimate(img)
    return jsonify(result)


@app.route("/api/compare", methods=["POST"])
def compare_dehaze():
    """Compare DehazeNet vs DehazeFormer on a foggy image.

    Accepts multipart/form-data:
      - image       : foggy image (required)
      - clear       : clear reference image (optional; enables PSNR/SSIM vs GT)
      - beta        : if > 0, synthesise fog on the image first (default 0)
      - n_warmup    : int, warm-up passes before timing (default 1)

    Returns JSON:
      {
        "dehazenet":    { image, psnr_vs_foggy, ssim_vs_foggy, psnr_vs_clear,
                          ssim_vs_clear, inference_ms, params, architecture },
        "dehazeformer": { ... same keys ... },
        "foggy_image":  base64 (the actual foggy input used),
        "summary":      { winner_psnr, winner_ssim, winner_speed, metrics }
      }
    """
    t0 = time.time()

    if "image" not in request.files and "image" not in request.form:
        return jsonify({"error": "No image provided"}), 400

    try:
        if "image" in request.files:
            img = _decode_image(request.files["image"])
        else:
            img = _decode_image(request.form["image"])
    except Exception as exc:
        return jsonify({"error": f"Image decode failed: {exc}"}), 400

    if img is None:
        return jsonify({"error": "Could not decode image"}), 400

    clear_img = None
    if "clear" in request.files:
        try:
            clear_img = _decode_image(request.files["clear"])
        except Exception:
            pass

    beta = float(request.form.get("beta", 0.0))
    n_warmup = int(request.form.get("n_warmup", 1))

    # Optionally synthesise fog on the input first
    foggy = img
    fog_meta: dict = {}
    if beta > 0:
        foggy, raw_meta = _fog_engine.synthesize(img, beta=beta)
        fog_meta = {
            "beta": raw_meta["beta"],
            "visibility_km": round(raw_meta["visibility_km"], 2),
            "transmission_mean": round(raw_meta["transmission_mean"], 4),
            "label": PhotorealisticFogEngine._beta_label(beta),
        }

    # Run comparison
    try:
        cmp_results = _comparator.compare(foggy, clear_bgr=clear_img, n_warmup=n_warmup)
    except Exception as exc:
        log.exception("Comparison failed: %s", exc)
        return jsonify({"error": str(exc)}), 500

    # Build response (encode images as base64)
    response: dict = {
        "foggy_image": _encode_image(foggy),
        "fog_meta": fog_meta,
        "summary": cmp_results["summary"],
        "total_ms": round((time.time() - t0) * 1000, 1),
    }

    for model_key in ("dehazenet", "dehazeformer"):
        entry = cmp_results[model_key]
        response[model_key] = {
            "image": _encode_image(entry["image"]),
            "psnr_vs_foggy": entry["psnr_vs_foggy"],
            "ssim_vs_foggy": entry["ssim_vs_foggy"],
            "psnr_vs_clear": entry["psnr_vs_clear"],
            "ssim_vs_clear": entry["ssim_vs_clear"],
            "inference_ms": entry["inference_ms"],
            "params": entry["params"],
            "architecture": entry["architecture"],
        }

    return jsonify(response)


@app.route("/api/fog_engine_info", methods=["GET"])
def fog_engine_info():
    """Return the 10-effect catalogue (metadata, no images).

    Returns JSON:
      {
        "model": "10-Effect Photorealistic Fog Engine",
        "effects": [ {id, key, name, short, description, physics, visual_output, default_on}, … ]
      }
    """
    from src.fog.fog_effects import TenEffectFogEngine
    return jsonify({
        "model": "10-Effect Photorealistic Fog Engine",
        "description": (
            "Physics-based photorealistic fog synthesis using the Koschmieder "
            "atmospheric scattering model. Each of the 10 effects can be "
            "toggled independently to study its contribution."
        ),
        "reference": "Koschmieder (1924), Beer-Lambert Law, Dark Channel Prior (He et al. 2009)",
        "effects": TenEffectFogEngine.catalog(),
    })


@app.route("/api/fog_generate", methods=["POST"])
def fog_generate():
    """Run the 10-Effect Fog Engine on an uploaded image.

    Accepts multipart/form-data:
      - image            : image file (required)
      - beta             : float fog density, default 1.5
      - seed             : optional int for reproducibility
      - effects_enabled  : JSON string {"depth": true, "sensor_noise": false, …}
      - return_intermediates : "true" / "false" (default "true")
      - mode             : "full" | "cumulative" | "single:<effect_key>"
                           "full"       → full pipeline, return intermediates
                           "cumulative" → 10 images adding one effect at a time
                           "single:key" → only one effect enabled

    Returns JSON:
      {
        "final"          : base64 foggy image,
        "effects_applied": [...],
        "metadata"       : {beta, visibility_km, transmission_mean, fog_label},
        "elapsed_ms"     : float,
        "intermediates"  : { effect_key: base64_image, … }  (if enabled)
      }
    """
    import json as _json

    t0 = time.time()
    if "image" not in request.files and "image" not in request.form:
        return jsonify({"error": "No image provided"}), 400

    try:
        if "image" in request.files:
            img = _decode_image(request.files["image"])
        else:
            img = _decode_image(request.form["image"])
    except Exception as exc:
        return jsonify({"error": f"Image decode failed: {exc}"}), 400

    if img is None:
        return jsonify({"error": "Could not decode image"}), 400

    beta = float(request.form.get("beta", 1.5))
    seed_raw = request.form.get("seed")
    seed = int(seed_raw) if seed_raw else None
    mode = request.form.get("mode", "full")
    ret_interm = request.form.get("return_intermediates", "true").lower() == "true"

    # Parse per-effect toggles
    effects_raw = request.form.get("effects_enabled", "{}")
    try:
        effects_enabled = _json.loads(effects_raw)
    except Exception:
        effects_enabled = {}

    from src.fog.fog_effects import FogEffectConfig

    try:
        if mode == "cumulative":
            steps = _ten_effect.apply_cumulative(img, beta=beta)
            return jsonify({
                "mode": "cumulative",
                "steps": [
                    {
                        "effect_id":   s["effect_id"],
                        "effect_key":  s["effect_key"],
                        "effect_name": s["effect_name"],
                        "image":       _encode_image(s["image"]),
                        "elapsed_ms":  s["elapsed_ms"],
                    }
                    for s in steps
                ],
                "total_ms": round((time.time() - t0) * 1000, 1),
            })

        elif mode.startswith("single:"):
            effect_key = mode.split(":", 1)[1]
            result_img = _ten_effect.apply_single_effect(img, effect_key, beta=beta)
            return jsonify({
                "mode": "single",
                "effect_key": effect_key,
                "image": _encode_image(result_img),
                "total_ms": round((time.time() - t0) * 1000, 1),
            })

        else:  # "full"
            cfg = FogEffectConfig(
                beta=beta,
                seed=seed,
                return_intermediates=ret_interm,
            )
            result = _ten_effect.apply(img, cfg=cfg, effects_enabled=effects_enabled)

            response: dict = {
                "mode": "full",
                "final": _encode_image(result["final"]),
                "effects_applied": result["effects_applied"],
                "metadata": result["metadata"],
                "elapsed_ms": result["elapsed_ms"],
                "total_ms": round((time.time() - t0) * 1000, 1),
            }
            if ret_interm and result.get("intermediates"):
                response["intermediates"] = {
                    k: _encode_image(v) for k, v in result["intermediates"].items()
                }
            return jsonify(response)

    except Exception as exc:
        log.exception("fog_generate failed: %s", exc)
        return jsonify({"error": str(exc)}), 500


@app.route("/api/compare_info", methods=["GET"])
def compare_info():
    """Return architecture summary for DehazeNet vs DehazeFormer (no image needed)."""
    from src.enhancement.dehazer import DehazeComparator
    return jsonify({
        "models": DehazeComparator.ARCHITECTURES,
        "metrics_explained": {
            "psnr_vs_foggy": "PSNR (dB) of dehazed vs foggy input — higher = more dehazing",
            "ssim_vs_foggy": "SSIM of dehazed vs foggy — higher = more structural change",
            "psnr_vs_clear": "PSNR (dB) of dehazed vs original clear image (if provided)",
            "ssim_vs_clear": "SSIM of dehazed vs clear — higher = better ground-truth recovery",
            "inference_ms": "Wall-clock inference time in milliseconds",
            "params": "Total trainable parameters",
        },
    })


if __name__ == "__main__":
    port = int(os.environ.get("FLASK_PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    log.info("FoggyDetect API starting on port %d (debug=%s)", port, debug)
    app.run(host="0.0.0.0", port=port, debug=debug)
