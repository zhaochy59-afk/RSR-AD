# RSR-AD: Reliable Self-Reference for Anomaly Detection

**Training-free, single-query zero-shot industrial anomaly detection and localization**

Chengyan Zhao, Rui Yang, Chenxi Zhang  
School of Artificial Intelligence, Sun Yat-sen University

## Overview

RSR-AD is a training-free framework for image-level anomaly classification and pixel-level anomaly localization. It improves the reliability of intra-image visual self-reference by addressing unreliable nearest-neighbor matches and inconsistent anomaly responses across input resolutions and feature depths.

- **Training-free:** no task-specific training or fine-tuning.
- **Single-query zero-shot:** each image is processed independently, without external normal reference images, target-domain memory banks, or cross-image matching.
- **Text-free localization:** pixel-level anomaly maps are derived entirely from visual token relationships within the query image.
- **Shared visual backbone:** a frozen CLIP–GEM encoder supports both semantic classification and visual localization.

## Method

<p align="center">
  <img src="assets/framework.png" alt="Overview of the RSR-AD framework" width="100%">
</p>

RSR-AD extracts L3 and L9 patch features from a shared, forked CLIP–GEM visual encoder at three input resolutions (240, 448, and 896). The framework introduces three complementary mechanisms:

- **Fixed Spatial Exclusion:** excludes spatially adjacent candidates before Self-KNN retrieval to reduce unreliable matches within defective regions.
- **Cross-Scale Reliability Aggregation:** integrates multi-resolution anomaly maps using neighborhood-tolerant ranking consistency to modulate their mean response.
- **Cross-Depth Reliability Fusion (CDRF):** selectively incorporates shallow- and deep-layer evidence through residual enhancement while retaining the deep-layer anomaly map as the primary prediction.

For image-level classification, global CLIP semantic scores are fused with local visual evidence from the final anomaly map. The object category is assumed to be known and is used for global semantic scoring only; pixel-level localization does not use language guidance.

## Results

Performance on the official test splits of MVTec AD and VisA, using the final All-Fixed configuration. All metrics are category-wise macro averages in percent, as reported in the manuscript.

| Dataset | Image AUROC ↑ | Image AP ↑ | Pixel AUROC ↑ | Pixel AP ↑ | AU-PRO ↑ | Pixel F1-max ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| MVTec AD | 91.85 | 96.46 | 89.09 | 36.93 | 83.89 | 39.95 |
| VisA | 79.75 | 83.35 | 92.19 | 15.77 | 82.92 | 21.74 |

Compared with the original self-reference configuration, spatial exclusion improves Pixel AP by **1.76** and **2.76 percentage points** on MVTec AD and VisA, respectively. Its measured additional inference latency is approximately **0.22%** on an NVIDIA Tesla V100S GPU (batch size 1; preprocessing and initialization excluded).

### Qualitative results

<p align="center">
  <img src="assets/qualitative.png" alt="Qualitative anomaly localization results on MVTec AD and VisA" width="65%">
</p>

<p align="center"><em>Representative ground-truth and predicted anomaly regions.</em></p>

## Getting started

### 1. Installation

From the repository root, install the dependencies in a PyTorch environment compatible with your CUDA version (Linux shell commands below):

```bash
pip install -r requirements.txt
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

A CUDA-enabled GPU is recommended for feature extraction. No target-domain training is required.

### 2. Pretrained backbone

RSR-AD uses OpenCLIP ViT-B/16-plus-240 with the GEM visual pathway. The compatible modified GEM implementation used in the FADE-based experiments and the pretrained checkpoint are external dependencies and are not included in the current source distribution.

Place the compatible `gem/` package in the repository root (or make it importable), and place the checkpoint at:

```text
models/openclip/clip/vit_b_16_plus_240-laion400m_e31-8fb26589.pt
```

The checkpoint path can also be changed in `configs/paper.yaml`. The backbone wrapper requires `gem.create_gem_model(...)` and a visual forward pass returning the GEM and original CLIP features. Standard OpenCLIP alone does not provide this interface. A matching GEM source revision is required; the exact revision is not included in this distribution.

### 3. Single-image inference

Use `configs/paper.yaml` for the final All-Fixed configuration. It enables `reference_mode: fixed_all` with `exclusion_radius: 0.05`, retaining the remaining original settings.

```bash
python scripts/predict.py /path/to/image.png \
    --classname bottle \
    --config configs/paper.yaml \
    --out results/predict
```

The script saves a raw anomaly map (`anomaly_map.npy`) and a visualization (`prediction.png`), and prints an image-level anomaly score. The score is intended for anomaly ranking, not as a calibrated probability.

## Benchmark evaluation

### Dataset preparation

Download MVTec AD and VisA from their official dataset providers and retain their directory structures:

```text
data/
├── mvtec_anomaly_detection/
│   ├── bottle/
│   │   ├── test/
│   │   └── ground_truth/
│   └── ...
└── VisA/
    ├── split_csv/1cls.csv
    ├── candle/Data/
    │   ├── Images/
    │   └── Masks/
    └── ...
```

Set `dataset.root` in `configs/mvtec.yaml` and `configs/visa.yaml` to the respective dataset directories. VisA follows the official `1cls.csv` test protocol. Ground-truth labels and masks are used only for evaluation.

### MVTec AD

```bash
python scripts/cache_features.py \
    --config configs/paper.yaml \
    --dataset-config configs/mvtec.yaml \
    --cache-dir results/cache_all_fixed

python scripts/evaluate.py \
    --config configs/paper.yaml \
    --dataset-config configs/mvtec.yaml \
    --cache-dir results/cache_all_fixed \
    --out results/mvtec
```

### VisA

```bash
python scripts/cache_features.py \
    --config configs/paper.yaml \
    --dataset-config configs/visa.yaml \
    --cache-dir results/cache_all_fixed

python scripts/evaluate.py \
    --config configs/paper.yaml \
    --dataset-config configs/visa.yaml \
    --cache-dir results/cache_all_fixed \
    --out results/visa
```

The cache stage saves per-image anomaly maps and semantic scores for efficient offline evaluation; it does not construct a cross-image reference memory bank. The evaluation stage runs without initializing CLIP and saves category-wise metrics and macro averages in `class_metrics.csv`. Use the floating-point (non-`_uint8`) metrics for comparison with the manuscript. Caches must match the selected configuration; Original-mode caches cannot be reused for All-Fixed evaluation.

<details>
<summary>Paper configuration</summary>

| Parameter | Value |
| :--- | :--- |
| Backbone | OpenCLIP ViT-B/16-plus-240 + GEM |
| Fork layer / patch feature layers | L7 / L3, L9 |
| Input resolutions | 240, 448, 896 |
| Self-KNN neighbor ratio | 0.009 |
| Number of neighbors | 2, 7, 28 |
| Spatial exclusion radii | 0, 0.05, 0.05 |
| Cross-scale alignment grid | 56 × 56 |
| Cross-scale neighborhood / modulation | 5 × 5 / 0.5 |
| CDRF shallow threshold / exponent | 0.90 / 3 |
| CDRF deep threshold / neighborhood | 0.60 / 3 × 3 |
| CDRF residual percentile / coefficient | 95 / 0.25 |
| Output map resolution / multiplier | 448 × 448 / 3.5 |
| Semantic logit scale | 100 |
| Local top-k / semantic fusion weight | 1% / 0.5 |

Spatial exclusion is applied to both L3 and L9 at resolutions 448 and 896; resolution 240 retains standard Self-KNN. The same configuration is used for both datasets.

</details>

## Repository structure

```text
RSR-AD/
├── assets/                # Framework and qualitative figures
├── configs/               # Model and dataset configurations
├── prompts/               # Normal and abnormal text prompts
├── rsr/
│   ├── anomaly/           # Self-reference, cross-scale and cross-depth fusion
│   ├── models/            # CLIP–GEM backbone and text scoring
│   ├── data/              # Dataset loading and preprocessing
│   ├── scoring/           # Global–local image scoring
│   ├── evaluation/        # Evaluation metrics
│   ├── visualization/     # Anomaly map visualization
│   └── utils/             # Cache management
├── scripts/
│   ├── predict.py         # Single-image inference
│   ├── cache_features.py  # Feature and score caching
│   ├── evaluate.py        # Benchmark evaluation
│   ├── ablation/          # Component and fusion experiments
│   └── analysis/          # Diagnostic analysis
├── requirements.txt
└── README.md
```

The repository includes research utilities for component, layer-depth, fusion, and image-scoring ablations. The dedicated final spatial-reference mechanism and latency benchmark scripts are not included in this distribution.

## Citation

If you find RSR-AD useful in your research, please cite the manuscript:

```bibtex
@unpublished{zhao_rsr_ad,
  title  = {RSR-AD: Reliable Self-Reference for Anomaly Detection},
  author = {Zhao, Chengyan and Yang, Rui and Zhang, Chenxi},
  note   = {Manuscript}
}
```

## Acknowledgments

This work builds upon FADE, CLIP/OpenCLIP, GEM, and WinCLIP-style prompt ensembles. We thank the authors of these projects and the creators of the MVTec AD and VisA datasets.
