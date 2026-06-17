# 🌫️ FoggyDetect

> Physics-based fog synthesis + YOLOv8 object detection for autonomous driving in adverse weather.

---

## Architecture Overview

```
┌──────────────────────────────────────────────────────────────────┐
│                        FoggyDetect Pipeline                      │
│                                                                  │
│  Clear Image ──► Depth Est. ──► Fog Engine ──► Foggy Dataset    │
│     (KITTI)      (MiDaS)      (Koschmieder)     (β-levels)      │
│                                    │                             │
│                         ┌──────────▼──────────┐                 │
│                         │  10-Step Physics     │                 │
│                         │  1. depth_norm       │                 │
│                         │  2. airlight         │                 │
│                         │  3. DCP transmission │                 │
│                         │  4. guided filter    │                 │
│                         │  5. physics t(x)     │                 │
│                         │  6. blend 45/55      │                 │
│                         │  7. DoF blur         │                 │
│                         │  8. sky gradient     │                 │
│                         │  9. Koschmieder      │                 │
│                         │ 10. sensor noise     │                 │
│                         └──────────┬──────────┘                 │
│                                    │                             │
│  Foggy Dataset ──► Curriculum ──► YOLOv8 ──► Evaluation        │
│                     (4 stages)    (train)     (per β level)     │
│                                    │                             │
│                            Flask API + HTML Demo                 │
│                                    │                             │
│                         Hugging Face Hub (free)                  │
└──────────────────────────────────────────────────────────────────┘
```

---

## Quick Start (5 commands)

```bash
# 1 – Install dependencies
pip install -r requirements.txt

# 2 – Open the demo instantly (no server required)
open web/index.html

# 3 – Start the real detection server
python app.py

# 4 – Demo fog synthesis on any image
python scripts/demo_fog.py --image photo.jpg --beta 0.1 0.5 1.0 2.0 4.0

# 5 – Run the full training pipeline (after data prep)
python scripts/train.py --config configs/train.yaml
```

---

## Demo

The web demo (`web/index.html`) works completely standalone in any browser.
When connected to the Flask server (`python app.py`, default port 5000), it
enables real YOLOv8 object detection on top of the fog synthesis.

**API endpoints:**

| Endpoint | Description |
|----------|-------------|
| `GET /` | Web demo |
| `GET /api/health` | Health check |
| `POST /api/fog` | Fog synthesis |
| `POST /api/detect` | Fog + detection |
| `POST /api/multi_fog` | Multi-level grid |
| `POST /api/density` | Fog density estimation |

---

## Training

### 1. Prepare KITTI dataset

```bash
python scripts/prepare_kitti.py \
  --src /path/to/kitti/training \
  --out data/raw/
```

KITTI download: https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=2d

### 2. Synthesise fog

```bash
python scripts/synthesize_fog.py \
  --input data/raw/images \
  --labels data/raw/labels \
  --output data/foggy/ \
  --beta 0.1 0.3 0.6 1.0 1.5 2.0 3.0 \
  --workers 4
```

### 3. Build splits

```bash
python scripts/build_splits.py \
  --foggy data/foggy/ \
  --output data/splits/
```

### 4. Train

```bash
python scripts/train.py --config configs/train.yaml
```

The fog curriculum gradually increases fog difficulty across 4 stages:
| Stage | Epochs | β range | Fog prob |
|-------|--------|---------|----------|
| foundation | 0–25% | 0.00–0.20 | 30% |
| adaptation | 25–55% | 0.10–0.50 | 60% |
| mastery | 55–80% | 0.30–1.20 | 80% |
| extreme | 80–100% | 0.50–2.00 | 90% |

---

## Evaluation

```bash
python scripts/evaluate.py --config configs/eval.yaml
```

Results are saved to `outputs/results/evaluation_results.json`, with metrics
(mAP50, mAP50-95, precision, recall) reported at each fog density level:
`clear (β=0)`, `light (β=0.1)`, `medium (β=0.5)`, `heavy (β=1.0)`, `dense (β=2.0)`.

---

## Requirements

| Category | Packages |
|----------|----------|
| Deep Learning | torch >= 2.3, torchvision >= 0.18, ultralytics >= 8.2 |
| Vision | opencv-contrib-python >= 4.9, Pillow >= 10.3, scikit-image >= 0.23 |
| Augmentation | albumentations >= 1.4.5 |
| Serving | flask >= 3.0, flask-cors >= 4.0 |
| Storage | huggingface_hub >= 0.23 |
| Monitoring | wandb >= 0.17, tensorboard >= 2.17 |
| Export | onnx >= 1.16, onnxruntime >= 1.18 |

Python ≥ 3.9 required.

---

## Dataset

**KITTI Object Detection Benchmark**
- 7,481 training images with 2D/3D annotations
- Classes used: Car, Pedestrian, Cyclist, Van, Truck
- Download: https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=2d

After fog synthesis at 7 β levels, the effective dataset size is **~52,000 training images**.

---

## Hugging Face Hub

```bash
cp .env.example .env
# edit .env with your HF_TOKEN and HF_USERNAME

python scripts/hf_workflow.py --setup
python scripts/hf_workflow.py --upload --weights outputs/foggydetect_run/weights/best.pt
python scripts/hf_workflow.py --download --local-dir outputs/checkpoints/
```

Repos: `{username}/foggydetect-dataset` and `{username}/foggydetect-models`

---

## Physics

Fog synthesis follows Koschmieder's (1924) atmospheric scattering model:

```
I(x) = J(x) · t(x) + A · (1 – t(x))
t(x) = exp(–β · d(x))
β    = 3.912 / V
```

Where `J` = clear pixel, `A` = atmospheric light, `t` = transmission,
`β` = extinction coefficient, `d` = scene depth, `V` = visibility (m).

---

## License

MIT License. See `LICENSE` for details.

## Citation

If you use FoggyDetect in your research, please cite:

```bibtex
@software{foggydetect2026,
  title  = {FoggyDetect: Physics-based Fog Synthesis for Object Detection},
  year   = {2026},
  url    = {https://github.com/yourusername/foggydetect}
}
```
## For reviewers
1. pip install -r requirements.txt
2. cp .env.example .env   # add HF token if downloading data
3. YOLO_WEIGHTS=outputs/foggydetect_run/weights/best.pt python3 app.py
4. Open http://127.0.0.1:5001