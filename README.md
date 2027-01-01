# Satellite Image Segmentation with SatMAE++ → SwinUNet

Building footprint extraction from aerial/satellite imagery using a hybrid **SatMAE++ (ViT-L) encoder** and **SwinUNet decoder**, augmented with **SAM pseudo-labels** and optional **GNN topology refinement**.

This notebook is a preserved companion experiment, not a second implementation
of the production app. The runnable upload app, CLI, tiled inference, and
evaluation scripts live in the separate
[remote-sensing-segmentation](https://github.com/ZJoker10/remote-sensing-segmentation)
repository. Results in the two repos come from different models, codebases,
and metric aggregations; **do not compare this repo's 0.8083 figure with that
repo's 0.8841 as one model or one benchmark**.

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red.svg)]()
[![Dataset](https://img.shields.io/badge/dataset-WHU_Building-green.svg)]()

![Architecture: SatMAE++ encoder, SwinUNet decoder, SAM pseudo-labels and GNN refinement](docs/architecture.jpeg)

---

## Table of Contents

- [Architecture](#architecture)
- [Key Features](#key-features)
- [Results](#results)
- [Dataset](#dataset)
- [Requirements](#requirements)
- [Setup & Usage](#setup--usage)
- [Configuration](#configuration)
- [Project Structure](#project-structure)
- [How It Works](#how-it-works)
- [License](#license)

---

## Architecture

```
RGB Image (256×256, 3 channels)
       │
       ▼
SatMAE++ Encoder (ViT-Large)
  • Pretrained on fMoW satellite imagery
  • 24 transformer blocks, 1024 embed dim
  • Multi-scale features at blocks [5, 11, 17, 23]
       │
       ▼
SwinUNet Decoder
  • Shifted window attention (4×4 → 8×8 windows)
  • Hierarchical upsampling: 16×16 → 32×32 → 64×64 → 128×128 → 256×256
  • Skip connections from encoder stages
       │
       ▼
Binary Mask (256×256) — per-pixel "building" vs "not building"
       │
       ├── SAM Pseudo-Labels (optional) — grid-prompted masks for unlabeled data
       │
       └── GNN Refinement (optional) — connected components + KNN message passing
```

---

## Key Features

- **SatMAE++ Backbone** — ViT-Large (1024-dim, 24-block) pretrained on multi-spectral satellite data via masked autoencoding. Position embeddings are interpolated to support flexible input resolutions (e.g., 14×14 → 16×16 grid).

- **SwinUNet Decoder** — Hierarchical decoder using shifted window (Swin) attention blocks. Progressively upsamples from 16×16 to 256×256 with multi-scale feature fusion from the encoder.

- **SAM Integration** — Meta's Segment Anything Model generates pseudo-labels on unlabeled data via grid prompting (16×16 point grid, merged via pixel-wise maximum). Complements ground-truth labels for semi-supervised learning.

- **GNN Refinement** — Optional graph neural network corrects building topology errors by:
  1. Extracting connected components from the raw mask
  2. Building a KNN graph over component centroids
  3. Running message passing (GCN-style) to refine boundary predictions

- **ComboLoss** — Hybrid BCE + Dice loss (1:1 weighted) for robust handling of class imbalance.

- **Training Optimizations**:
  - Mixed precision (AMP) via `torch.amp.GradScaler`
  - Gradient clipping (max norm = 1.0)
  - Cosine annealing LR schedule with AdamW
  - Multi-LR (3e-5 backbone, 3e-4 decoder/downstream)
  - Model checkpointing (best val IoU saved)

- **Comprehensive Logging** — Training history (`training_history.json`) and test results (`training_results.json`) saved to disk with per-epoch IoU, F1, and loss.

---

## Results

> **Evidence status (read before quoting these numbers).** The table below has
> **not** been independently reproduced from this checkout. No trained
> checkpoint, `training_history.json`, `training_results.json`, WHU dataset, or
> encoder/SAM weights are committed to this repository, and no committed
> artifact contains the 0.8083 test result. The metrics are retained as the
> results reported by the author's prior training runs; they are **reported
> claims, not verified measurements in this checkout**.

| Metric | Frozen Encoder | Unfrozen Encoder (30 epochs) |
|--------|---------------|----------------------------|
| **Best Val IoU** | 0.5590 | **0.8126** |
| **Test IoU** | 0.5590 ± 0.3141 | **0.8083 ± 0.1412** |
| **Test F1** | 0.4128 ± 0.3180 | **0.7961 ± 0.1307** |
| **Epochs** | 3 | **30** |
| **Training Data** | 10% (~474 images) | **100% (4,736 images)** |

**Reported configuration for the 0.8083 WHU test IoU row** (from the prior
run documented here; not reproducible from committed artifacts alone):

- **Dataset/task:** WHU Building Dataset, binary building segmentation; train
  split 4,736 images, validation split 1,036, held-out test split 2,416 images
  (256×256 tiles, as listed under [Dataset](#dataset)).
- **Model/checkpoint config:** SatMAE++ ViT-L encoder + SwinUNet decoder,
  `satmae_pp.pth` satellite checkpoint supplied (`SATMAE_CKPT`), `FREEZE_ENCODER
  = False` (full encoder + decoder fine-tune), `IMG_SIZE = 256`, `BATCH_SIZE =
  8`, `USE_SAM_PSEUDO = False` (no SAM pseudo-labels), combo BCE + Dice loss,
  backbone LR `3e-5`, decoder LR `3e-4`, `NUM_EPOCHS = 30`,
  `TRAIN_SUBSET_FRAC = 1.0` (full 4,736-image train split and full validation
  split).
- **Split/aggregation:** the notebook's `compute_iou` / `compute_f1` threshold
  raw logits at `0.0` (sigmoid 0.5) and compute IoU and F1 **per image**, then
  report mean ± standard deviation across evaluated test images (not a global
  pixel-pooled IoU). There is no committed log showing which test-set slice or
  final aggregation produced `0.8083 ± 0.1412`; the notebook's `evaluate()` cell
  as committed subsamples the test loader to 16 images, so full 2,416-tile
  evaluation is unverified here.

What **is** present in the committed notebook outputs is a different, smaller
quick run (notebook Cell 15 as committed): `NUM_EPOCHS = 3`,
`TRAIN_SUBSET_FRAC = 0.05` (5% of train/val), `FREEZE_ENCODER = False`,
`USE_SAM_PSEUDO = False`, `IMG_SIZE = 256`, `BATCH_SIZE = 8`, with `SATMAE_CKPT`
set to a local Windows path. Its saved outputs report `Best Val IoU: 0.5628`
and a **16-image test subset** (sampled from 2,416) with `Test IoU: 0.5603 ±
0.2900`, `Test F1: 0.4818 ± 0.3388`. The committed figures and PDF are kept as
history; they do not establish the table's 30-epoch numbers.

> **Which settings produced the table:** the reported 30-epoch row used
> `NUM_EPOCHS = 30` and `TRAIN_SUBSET_FRAC = 1.0` (the full 4,736-image training
> split). The configuration table further down lists the notebook's committed
> **quick-start defaults** (3 epochs on 5% of the data), which are not the
> settings behind the table.

Unfrozen training with 30 epochs is reported to yield **+0.25 IoU gain** (44%
relative improvement) with **halved standard deviation**; treat this comparison
as an author-reported claim pending a full committed evaluation run.

![Predictions on held-out WHU tiles — input, ground truth and predicted mask](docs/predictions.png)

<p align="center">
  <img src="docs/training_curves.png" width="48%" alt="Training and validation curves" />
  <img src="docs/training_history.png" width="48%" alt="Per-epoch loss and IoU history" />
</p>

---

## Protocol comparison with `remote-sensing-segmentation`

The two repositories are kept separate and their WHU scores are **not
comparable**. An ablation table is not published because it cannot be computed
from the committed artifacts: neither repo contains the WHU dataset, trained
checkpoints, or encoder weights, and the protocols differ in resolution,
architecture, training budget and aggregation.

| Aspect | `satellite-building-segmentation` (this repo) | `remote-sensing-segmentation` |
|---|---|---|
| Headline | Reported **0.8083 ± 0.1412 test IoU / 0.7961 ± 0.1307 F1** (SatMAE++ ViT-L + SwinUNet, 30 epochs, full train). No committed artifact contains this score. Committed notebook outputs are a 3-epoch / 5%-data quick run: **0.5603 ± 0.2900 IoU on 16 test images** | **0.8841 test IoU / 0.9385 F1** (phase 1 ResNet34 U-Net, `tools/eval_whu_test.py`) |
| WHU splits | 4,736 train / 1,036 val / 2,416 test | 4,736 train / 1,036 val / 2,416 test |
| Input resolution | resized to 256×256 (bilinear image, nearest mask) | 512×512 (native tiles) |
| Threshold | logit > 0.0 (sigmoid 0.5) | sigmoid 0.5 |
| Aggregation | **per-image IoU**, then mean ± std; empty/empty tiles count as IoU = 1.0 (`union == 0 → 1`) | **global pixel TP/FP/FN** pooled over all 2,416 test tiles (`SegmentationMetrics`) |
| Test coverage | committed code evaluates a `random.Random(42)` **16-image subset** (cells 32–33); no committed log shows a full 2,416-tile run | all 2,416 tiles |
| Reproducibility | needs authorized WHU data + SatMAE++ weights + rerun (assets not committed) | needs authorized WHU data + phase 1 checkpoint (assets gitignored) |

**Decision: keep both repos, do not merge, do not present 0.8083 vs 0.8841 as a
head-to-head.** This repo is a preserved notebook experiment and the other repo
is the production app/CLI with protocol scripts. A fair ablation (ResNet34
U-Net vs SatMAE++/Swin at identical resolution and aggregation) requires
retraining both on authorized data and committing the scripts/logs, which is
not possible from the current checkouts.

## Dataset

### WHU Building Dataset

Aerial RGB imagery (Christchurch, NZ) with binary building/non-building labels at 256×256 resolution.

| Split | Images | Description |
|-------|--------|-------------|
| **Train** | 4,736 | Training with data augmentation |
| **Validation** | 1,036 | Validation for hyperparameter tuning |
| **Test** | 2,416 | Held-out test set for final evaluation |

**Directory structure:**
```
WHU/
├── train/
│   ├── image/    # *.tif RGB images
│   └── label/    # *.tif binary masks
├── val/
│   ├── image/
│   └── label/
└── test/
    ├── image/
    └── label/
```

---

## Requirements

- **Python**: 3.10+
- **PyTorch**: 2.x (tested with 2.12.1+cu130)
- **GPU**: CUDA-capable with 8+ GB VRAM (tested on RTX 5070 Laptop)
- **OS**: Windows 11 / Linux (WSL compatible)

### Key Dependencies

```
torch>=2.0
torchvision
timm
numpy
matplotlib
tqdm
scikit-image
segment-anything          # for SAM pseudo-labels (optional)
torch-geometric           # for GNN refinement (optional)
```

---

## Setup & Usage

### 1. Clone / Download

Place the notebook and files in your working directory:

```
your_project/
├── satellite_segmentation_pretrained.ipynb
├── sam_vit_h.pth                     # SAM checkpoint (download separately)
├── WHU/                              # Dataset
└── satmae_pp.pth                     # SatMAE++ checkpoint (optional)
```

### 2. Install Dependencies

```bash
pip install torch torchvision timm numpy matplotlib tqdm scikit-image
pip install segment-anything          # optional: for SAM
pip install torch-geometric scipy     # optional: for GNN refinement
```

### 3. Configure Paths

In **Cell 15** of the notebook, set authorized local paths. The committed cell
currently has `NUM_EPOCHS = 3`, `TRAIN_SUBSET_FRAC = 0.05`, and `SATMAE_CKPT`
pointing at a local Windows path; update them for your run:

```python
DATA_ROOT = "WHU"                                   # or your authorized local WHU path
SAM_CKPT = None                                     # or authorized sam_vit_h.pth path
SATMAE_CKPT = "satmae_pp.pth"                       # authorized SatMAE++ path, or None for timm weights
FREEZE_ENCODER = False                              # False = full fine-tune
NUM_EPOCHS = 30                                     # reported run used 30
TRAIN_SUBSET_FRAC = 1.0                             # reported run used full train split
```

**Assets and restrictions:** the WHU Building Dataset and SatMAE++ (as well as
SAM) weights are **not** committed here and are not redistributed by this
repository. Obtain them under their own terms (WHU is research-use; check the
upstream terms before any other use) and do not commit or share weights or
dataset files. The code license below (MIT) does not grant rights to those
assets. The notebook's saved outputs came from the quick 3-epoch/5% run with a
16-image test subset (see [Results](#results)); that checkpoint is not
committed, so no inference can be run from this checkout without authorized
assets.

### 4. Run

```bash
jupyter notebook satellite_segmentation_pretrained.ipynb
```

Then **Restart & Run All** (Runtime → Run all).

### 5. Output Files

| File | Description |
|------|-------------|
| `best_satmae_swinunet.pth` | Best model checkpoint (by val IoU) |
| `training_history.json` | Per-epoch train/val loss, IoU, F1 |
| `training_results.json` | Final test set metrics |
| `docs/predictions.png` | Side-by-side visualization (image, ground truth, prediction, GNN-refined) |
| `docs/training_curves.png` | Loss and IoU curves over epochs |
| `docs/architecture.jpeg` | Encoder / decoder / pseudo-label / GNN pipeline diagram |

---

## Configuration — notebook quick-start defaults (Cell 15 as committed)

These are the values currently saved in **Cell 15** of the notebook (a quick
run that finishes in minutes). The [Results](#results) table's reported row
used `NUM_EPOCHS = 30` and `TRAIN_SUBSET_FRAC = 1.0`.

| Parameter | Committed value | Description |
|-----------|-----------------|-------------|
| `DATA_ROOT` | `"WHU"` | Path to WHU dataset (relative or absolute) |
| `IMG_SIZE` | `256` | Input/output image size |
| `BATCH_SIZE` | `8` | Batch size (adjust based on GPU memory) |
| `NUM_EPOCHS` | `3` | Number of training epochs (reported table row used 30) |
| `FREEZE_ENCODER` | `False` | Freeze SatMAE++ backbone parameters |
| `TRAIN_SUBSET_FRAC` | `0.05` | Fraction of training/validation data (reported table row used 1.0) |
| `SAM_CKPT` | `None` | Path to SAM checkpoint (or `None`) |
| `SATMAE_CKPT` | local Windows path | Change to an authorized local SatMAE++ checkpoint (or `None` for timm weights) |
| `USE_SAM_PSEUDO` | `False` | Enable SAM pseudo-labels |
| `BACKBONE_LR` | `3e-5` | Learning rate for backbone |
| `DECODER_LR` | `3e-4` | Learning rate for decoder |

---

## How It Works

### SatMAE++ Encoder (Cell 3)

Loads a ViT-Large backbone from `timm` (ImageNet-21k pretrained). If a SatMAE++ checkpoint is provided, it loads the satellite-pretrained weights and interpolates the 1D position embedding sequence to match the model's 2D patch grid (e.g., 14×14 → 16×16). Intermediate features are extracted via forward hooks at blocks [5, 11, 17, 23] for multi-scale decoding.

### SwinUNet Decoder (Cells 4–6)

A 5-stage decoder that reverses the encoder's spatial compression:
- **Stage 1**: Embedding projection + Swin blocks at 16×16
- **Stage 2**: Pixel shuffle upsampling to 32×32 + Swin blocks
- **Stage 3**: Upsampling to 64×64 + Swin blocks
- **Stage 4**: Upsampling to 128×128 + Swin blocks
- **Stage 5**: Upsampling to 256×256 + final Conv2d → binary logits

Each stage fuses features from the corresponding encoder level via skip connections.

### SAM Pseudo-Labels (Cell 8)

Generates pseudo-ground-truth masks for training data using SAM with grid prompting. A 16×16 grid of point prompts is fed to SAM, and the resulting masks are merged via pixel-wise maximum. Falls back gracefully if the SAM checkpoint is not found.

### GNN Refinement (Cells 20–21)

Post-processing step that corrects topological errors in predictions:
1. **Connected Components**: Extract individual building instances from binary mask
2. **KNN Graph**: Build graph connecting nearby component centroids
3. **Message Passing**: GCN-style refinement adjusts boundary pixels based on neighborhood context

Gracefully disabled if `torch-geometric` is not installed or `refine_mask` is not defined.

### Loss Function (Cell 10)

**ComboLoss** = 0.5 × BCE + 0.5 × Dice

- **BCE**: Per-pixel binary cross-entropy for classification
- **Dice**: Overlap-based loss that handles class imbalance naturally

Metrics tracked: IoU (Intersection over Union) and F1 (Dice coefficient).

---

## Project Structure

```
├── satellite_segmentation_pretrained.ipynb   # Main notebook (42 cells)
├── README.md                                 # This file
├── requirements.txt                          # Python dependencies
├── docs/                                     # Architecture, predictions, curves
│
├── best_satmae_swinunet.pth                  # Generated by a run; NOT committed
├── training_history.json                     # Generated by a run; NOT committed
├── training_results.json                     # Generated by a run; NOT committed
│
├── sam_vit_h.pth                             # SAM checkpoint (download separately; not committed)
├── satmae_pp.pth                             # SatMAE++ checkpoint (optional; not committed)
│
├── WHU/                                      # Dataset (download separately; not committed)
│   ├── train/{image/, label/}
│   ├── val/{image/, label/}
│   └── test/{image/, label/}
│
├── papers/                                   # Reference papers
└── checkpoint_path/                          # Previous checkpoints (legacy)
```

---

## Notebook Cell Map

| Cell | Section | Description |
|------|---------|-------------|
| 1–2 | Environment | Dependencies, reproducibility, device setup |
| 3 | SatMAE++ | Encoder: ViT-Large + checkpoint loading + pos_embed interpolation |
| 4–6 | SwinUNet | Decoder stages, fixed dimensions, full model assembly |
| 7 | Optimizer | Multi-LR AdamW with parameter group separation |
| 8 | SAM | Pseudo-label generator with grid prompting |
| 9 | Dataset | WHU dataset loader with SAM integration |
| 10 | Loss | ComboLoss (BCE + Dice) + IoU/F1 metrics |
| 11 | Training | train_epoch, val_epoch, train_model with checkpointing |
| 12–13 | Results | Plotting, visualization with GNN refinement |
| 14–14b | Quick Test | 2-epoch dummy test + 8-image WHU subset test |
| 15 | Config | Training configuration constants |
| 16 | Full Training | Data loading, model init, train + evaluate loop |
| 17 | Test Eval | Standalone test evaluation |
| 18 | Visualization | Metric plots + prediction display |
| 19 | Ablation | Comparison with/without SatMAE++ pretraining |
| 20–21 | GNN | Graph construction + topology refinement |

---

## License

MIT

---

## References

1. **SatMAE++** — Noman et al., "Rethinking Transformers Pre-training for Multi-Spectral Satellite Imagery" (CVPR 2024)
2. **SwinUNet** — Cao et al., "SwinUNet: Unet-like Pure Transformer for Medical Image Segmentation"
3. **Segment Anything** — Kirillov et al., "Segment Anything" (ICCV 2023)
4. **WHU Building Dataset** — Ji et al., "Fully Convolutional Networks for Multisource Building Extraction"
