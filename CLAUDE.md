# CLAUDE.md - FoggyDetect Project Memory

## What this project does

FoggyDetect synthesises photorealistic fog on clear road images using the
Koschmieder atmospheric scattering equation, trains YOLOv8 object detectors on
the synthetic foggy images, and evaluates detection accuracy at each fog density
level. A Flask backend with a standalone HTML frontend provides a live demo.
Datasets and model weights are stored free on Hugging Face Hub.

## Project structure

```
foggydetect/
├── app.py                         Flask API backend (5 endpoints)
├── CLAUDE.md                      This file – project memory
├── README.md                      Quick-start and architecture overview
├── requirements.txt               All pip dependencies
├── .env.example                   Environment variable template
├── .gitignore                     Python / data / model ignores
│
├── src/
│   ├── fog/
│   │   ├── photorealistic_fog.py  ★ Main fog engine (10-step pipeline)
│   │   ├── physics_fog.py         DarkChannelPrior + AnisotropicFogGenerator
│   │   └── hybrid_fog.py          FrequencyFogInjector + HybridFogEngine
│   ├── depth/
│   │   └── depth_estimator.py     MiDaS monocular depth wrapper
│   ├── dataset/
│   │   ├── kitti_converter.py     KITTI → YOLO label converter
│   │   ├── split_builder.py       Build train/val/test splits
│   │   └── foggy_dataset.py       PyTorch Dataset with on-the-fly fog
│   ├── enhancement/
│   │   └── dehazer.py             ZeroDCE++ + DehazeFormer + FogEnhancer
│   ├── models/
│   │   ├── yolo_wrapper.py        FoggyYOLO (train/eval/predict/export)
│   │   └── ensemble.py            ModelEMA + FogDensityEstimator + WBF
│   ├── training/
│   │   ├── curriculum.py          Fog curriculum scheduler (4 stages)
│   │   └── trainer.py             FoggyDetectTrainer orchestrator
│   ├── evaluation/
│   │   └── evaluator.py           Per-fog-level evaluation pipeline
│   ├── storage/
│   │   └── hf_hub_manager.py      Hugging Face Hub upload/download
│   └── utils/
│       └── logging_utils.py       setup_logging / load_yaml / save_yaml
│
├── configs/
│   ├── dataset.yaml               YOLO dataset config (8 classes: 5 vehicles + 3 animals)
│   ├── train.yaml                 Standard training hyperparameters
│   ├── train_advanced.yaml        High-resolution / ensemble config
│   └── eval.yaml                  Evaluation config with fog levels
│
├── scripts/
│   ├── prepare_kitti.py           Symlink KITTI images, convert labels
│   ├── prepare_coco.py            Convert COCO cat/dog + Open Images deer
│   ├── synthesize_fog.py          Batch fog synthesis (parallel)
│   ├── build_splits.py            Write train/val/test .txt files
│   ├── train.py                   Launch training
│   ├── evaluate.py                Evaluate across fog levels
│   ├── demo_fog.py                Demo fog on a single image
│   ├── export_model.py            Export .pt -> ONNX/TorchScript
│   └── hf_workflow.py             Upload/download to HF Hub
│
├── web/
│   └── index.html                 Full single-page web demo (no build step)
│
└── data/
    ├── raw/images/                 Clear source images
    ├── raw/labels/                 YOLO labels for clear images
    ├── raw/depth/                  MiDaS depth maps (.npy)
    ├── foggy/                      Synthesised beta_* directories
    ├── splits/                     train.txt / val.txt / test.txt
    └── outputs/
        ├── checkpoints/            Model .pt files
        ├── onnx/                   Exported ONNX files
        └── results/                JSON evaluation reports
```

## Core physics

```
Koschmieder equation (1924):
  I(x) = J(x) · t(x) + A · (1 – t(x))

Beer-Lambert law:
  t(x) = exp(–β · d(x))

Visibility law:
  β = 3.912 / V      (V in metres)
```

### Physical constants (never change)
| Constant       | Value   | Meaning                         |
|----------------|---------|---------------------------------|
| D_MAX_METRES   | 80.0    | Max scene depth (m)             |
| GAMMA          | 0.10    | Depth-to-transmission scale     |
| OMEGA          | 0.95    | DCP omega (retains slight haze) |
| DCP_PATCH      | 15      | Dark channel patch size (px)    |
| GUIDED_RADIUS  | 60      | Guided filter radius            |
| GUIDED_EPS     | 1e-3    | Guided filter regularisation    |
| ALPHA_SKY      | 0.12    | Sky airlight gradient strength  |

### β → Visibility table
| β    | Visibility | Label        |
|------|------------|--------------|
| 0.1  | 39 km      | light haze   |
| 0.3  | 13 km      | light fog    |
| 0.6  | 6.5 km     | moderate     |
| 1.0  | 3.9 km     | dense fog    |
| 1.5  | 2.6 km     | very dense   |
| 3.0  | 1.3 km     | extreme      |
| 5.0  | 780 m      | pea-souper   |

## Unified class scheme (8 classes)

| ID | Class | Category | Label Source | Dataset |
|----|-------|----------|--------------|---------|
| 0 | Car | Vehicle | KITTI | KITTI Object Detection |
| 1 | Pedestrian | Person | KITTI | KITTI Object Detection |
| 2 | Cyclist | Person | KITTI | KITTI Object Detection |
| 3 | Van | Vehicle | KITTI | KITTI Object Detection |
| 4 | Truck | Vehicle | KITTI | KITTI Object Detection |
| 5 | Cat | Animal | COCO id=17 | COCO 2017 |
| 6 | Dog | Animal | COCO id=18 | COCO 2017 |
| 7 | Deer | Animal | OI /m/09kx5 | Open Images v7 |

## Key classes

| Class | File | Purpose | Main Methods |
|-------|------|---------|--------------|
| PhotorealisticFogEngine | src/fog/photorealistic_fog.py | 10-step physics fog | synthesize(), synthesize_multi_level() |
| DarkChannelPrior | src/fog/physics_fog.py | DCP estimation | dark_channel(), estimate_airlight(), estimate_transmission() |
| AnisotropicFogGenerator | src/fog/physics_fog.py | Spatially-varying fog | apply() |
| FrequencyFogInjector | src/fog/hybrid_fog.py | FFT-domain fog | apply() |
| HybridFogEngine | src/fog/hybrid_fog.py | Physics + FFT blend | apply(), batch_synthesize() |
| MiDaSDepthEstimator | src/depth/depth_estimator.py | Monocular depth | estimate(), process_directory() |
| FoggyDetectionDataset | src/dataset/foggy_dataset.py | PyTorch dataset | __getitem__() |
| COCOConverter | src/dataset/coco_converter.py | COCO/OI → YOLO (animals) | convert_coco_to_yolo(), convert_openimages_deer_to_yolo() |
| ZeroDCEPlusPlus | src/enhancement/dehazer.py | Dehazing (curve) | forward() |
| DehazeFormer | src/enhancement/dehazer.py | Dehazing (Swin) | forward() |
| FogEnhancer | src/enhancement/dehazer.py | Unified enhancer | enhance() |
| FoggyYOLO | src/models/yolo_wrapper.py | YOLOv8 wrapper | train(), evaluate(), predict(), export() |
| ModelEMA | src/models/ensemble.py | EMA weight averaging | update() |
| FogDensityEstimator | src/models/ensemble.py | Fog density features | estimate() |
| FogAwareEnsemble | src/models/ensemble.py | Adaptive ensemble | predict() |
| FogCurriculumScheduler | src/training/curriculum.py | Curriculum schedule | get_params(), log_schedule() |
| FoggyDetectTrainer | src/training/trainer.py | Training orchestration | run() |
| FogEvaluator | src/evaluation/evaluator.py | Per-fog evaluation | run(), evaluate_on_foggy_images() |
| HFHubManager | src/storage/hf_hub_manager.py | HF Hub I/O | upload_model(), download_model() |

## Flask API endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | / | Serve web demo (index.html) |
| GET | /api/health | Health check + model status |
| POST | /api/fog | Apply fog synthesis; returns base64 foggy image |
| POST | /api/detect | Apply fog + YOLOv8 detection; returns annotated image |
| POST | /api/multi_fog | Multiple beta levels at once; returns dict |
| POST | /api/density | Estimate fog density from image features |

All POST endpoints accept `multipart/form-data` with an `image` field.

## HF Hub storage

| Item | Repo | Convention |
|------|------|------------|
| Dataset | {username}/foggydetect-dataset | beta_* subdirectories |
| Models | {username}/foggydetect-models | foggydetect_best.pt |
| Results | {username}/foggydetect-models | results/ subdirectory |

Key methods: `setup_repos()`, `upload_model()`, `upload_dataset()`, `download_model()`

## Training hyperparameters + fog curriculum

| Stage | Epochs | β range | Fog prob |
|-------|--------|---------|----------|
| foundation | 0–25% | 0.00–0.20 | 30% |
| adaptation | 25–55% | 0.10–0.50 | 60% |
| mastery | 55–80% | 0.30–1.20 | 80% |
| extreme | 80–100% | 0.50–2.00 | 90% |

Default: YOLOv8m, 100 epochs, batch=16, imgsz=640, AdamW lr=0.001, AMP=True

## Run commands

```bash
# 1. Install
pip install -r requirements.txt

# 2. Prepare KITTI data
python scripts/prepare_kitti.py --src /path/to/kitti --out data/raw/

# 3. Synthesise fog (8 beta levels, 4 workers)
python scripts/synthesize_fog.py \
  --input data/raw/images --labels data/raw/labels \
  --output data/foggy/ --beta 0.1 0.3 0.6 1.0 1.5 2.0 3.0 --workers 4

# 4. Build splits
python scripts/build_splits.py --foggy data/foggy/ --output data/splits/

# 5. Train
python scripts/train.py --config configs/train.yaml

# 6. Evaluate
python scripts/evaluate.py --config configs/eval.yaml

# 7. Demo (single image)
python scripts/demo_fog.py --image photo.jpg --beta 0.1 0.5 1.0 2.0

# 8. Export ONNX
python scripts/export_model.py \
  --weights outputs/foggydetect_run/weights/best.pt --format onnx

# 9. Upload to HF Hub
python scripts/hf_workflow.py --setup --upload \
  --weights outputs/foggydetect_run/weights/best.pt

# 10. Web demo (open browser, no Flask)
open web/index.html

# 11. Full Flask API
python app.py
```

## Known limitations and gotchas

1. `cv2.ximgproc.guidedFilter` requires `opencv-contrib-python`, not `opencv-python`.
2. MiDaS model download requires internet access on first run (~400 MB).
3. KITTI dataset requires manual download from the official website (login required).
4. On Apple Silicon (M1/M2), use `device: mps` or leave empty for auto-detection.
5. The `data/` directory is not tracked by git (only `.gitkeep` files).
6. Flask debug mode enables auto-reload; disable in production.
7. HF_TOKEN must be set in `.env` or environment for upload operations.
8. `FogAwareEnsemble` with RT-DETR requires `ultralytics >= 8.2` and a trained RT-DETR checkpoint.
9. `ZeroDCEPlusPlus` and `DehazeFormer` start with random weights; fine-tune on dehaze datasets.
10. `synthesize_multi_level()` applies a new random seed each call by default.

## Enhancement ideas / next steps

1. Fine-tune `DehazeFormer` on RESIDE / Foggy Cityscapes for real dehazing.
2. Add TensorRT export and benchmarking script.
3. Integrate MiDaS depth estimation into the fog pipeline automatically.
4. Add a Gradio interface as an alternative to Flask.
5. Support video input in the Flask API (frame-by-frame processing).
6. Add a confusion-matrix endpoint per fog density level.
7. Implement test-time augmentation (TTA) in `FogAwareEnsemble`.
8. Train on Foggy Cityscapes + DENSE datasets for generalisation.
9. Add ONNX Runtime inference path in `FoggyYOLO` for CPU deployment.
10. Implement curriculum-aware data loader (swap beta ranges per epoch).

## References

1. Koschmieder, H. (1924). Theorie der horizontalen Sichtweite.
2. He, K., Sun, J., & Tang, X. (2011). Single image haze removal using dark channel prior. TPAMI.
3. Li, B., et al. (2018). Benchmarking single-image dehazing and beyond. TIP.
4. Sakaridis, C., et al. (2018). Semantic foggy scene understanding with synthetic data. IJCV.
5. Redmon, J., & Farhadi, A. (2018). YOLOv3: An incremental improvement. arXiv.
6. Wang, C.-Y., et al. (2023). YOLOv9: Learning what you want to learn. arXiv.
7. Jocher, G. (2023). Ultralytics YOLOv8. GitHub.
8. Ranftl, R., et al. (2021). Vision transformers for dense prediction (DPT). ICCV.
9. Li, C., et al. (2021). Zero-DCE++: Low-light image enhancement. CVPR.
10. Song, Y., et al. (2023). Vision Transformer Adapter for Dense Predictions. ICLR.

Last updated: 2026-06-13
