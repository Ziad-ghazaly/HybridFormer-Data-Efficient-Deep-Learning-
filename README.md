# HybridFormer: Data-Efficient Deep Learning for EEG Motor Classification

[![Paper](https://img.shields.io/badge/IEEE_Access-Published-blue)](https://doi.org/10.1109/ACCESS.2026.3674967)
[![Python](https://img.shields.io/badge/Python-3.8+-green)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.12+-orange)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-CC_BY_4.0-lightgrey)](https://creativecommons.org/licenses/by/4.0/)

Official implementation of the paper:

> **HybridFormer: Data-Efficient Deep Learning for High-Dimensional Spatiotemporal Classification with Application to Neural Signal Processing**  
> Ghada Abdelhady, Abdulrahman Ghandoura, Abdullah Alajmi, Ziad Ghazaly  
> *IEEE Access*, 2026. DOI: [10.1109/ACCESS.2026.3674967](https://doi.org/10.1109/ACCESS.2026.3674967)

---

## Overview

HybridFormer is a hybrid CNN–BiLSTM–Attention architecture for data-efficient multichannel spatiotemporal classification, validated on high-gamma (70–150 Hz) EEG motor imagery. The key design principle is an **ordered integration pipeline**: spatial features are compressed via squeeze-and-excitation channel attention *before* the BiLSTM, and learned Q/K/V temporal self-attention operates *after* recurrent encoding.

**Key results on the 128-channel High-Gamma Dataset:**

| Model | Within-Subject Acc. | Cross-Subject Acc. | Parameters |
|---|---|---|---|
| FBCSP + SVM | 73.2 ± 4.1% | 61.5 ± 3.8% | — |
| EEGNet | 79.6 ± 3.5% | 67.2 ± 4.2% | 0.3M |
| DeepConvNet | 81.4 ± 3.8% | 69.8 ± 3.9% | 0.9M |
| CNN-LSTM | 84.5 ± 3.2% | 73.1 ± 4.1% | 1.2M |
| BENDR (Transformer) | 82.7 ± 4.0% | 68.3 ± 4.5% | 4.2M |
| EEG-Conformer | 85.1 ± 3.4% | 72.8 ± 3.8% | 3.1M |
| **HybridFormer (ours)** | **91.2 ± 2.8%** | **78.5 ± 3.4%** | **1.8M** |

All comparisons statistically significant (p < 0.001, large effect sizes, Bonferroni-corrected).

---

## My Contribution

This repository contains the **full technical implementation** of the paper. My responsibilities covered every aspect of the engineering and experimental pipeline:

- **EEG preprocessing pipeline**: MNE-Python integration, 1 Hz high-pass + 50 Hz notch filtering, Continuous Wavelet Transform (CWT)-based high-gamma sub-band extraction (70–90, 90–110, 110–130, 130–150 Hz), log-power feature computation, average referencing
- **Model implementation**: `EEGHybridFormer` (CNN + BiLSTM + SE channel attention + Q/K/V self-attention), `TransformerBaseline`, `CNNLSTMBaseline` in PyTorch
- **Training infrastructure**: Adam optimizer, ReduceLROnPlateau scheduler, gradient clipping, early stopping, mixed-precision support
- **Augmentation pipeline**: Temporal shifting (±100 ms), temporal masking — implemented with strict fold-level partitioning to prevent data leakage
- **LOSO cross-validation**: Leave-One-Subject-Out framework with incremental saving, resume-from-checkpoint, per-fold confusion matrices and ROC curves
- **Statistical analysis**: Paired t-tests, Wilcoxon signed-rank tests, Cohen's d effect sizes, Bonferroni correction, 95% confidence intervals
- **Cross-dataset validation**: BCI Competition IV Dataset 2a (22-channel) and PhysioNet (64-channel) with channel matching and sampling rate harmonization
- **Literature review**: Surveyed the EEG/BCI deep learning landscape; conducted domain study of MNE-Python, high-gamma neuroscience, and state-of-the-art hybrid architectures

The novel architecture was proposed by Prof. Ghada Abdelhady. All implementation, experimentation, debugging, and validation were my work.

---

## Architecture

```
Input: (B × 128 channels × 400 timepoints × 4 sub-bands)
           │
    ┌──────▼──────┐
    │  Spatial    │  Conv2d(128→32, kernel 128×1)
    │  Conv + BN  │  + ELU activation
    └──────┬──────┘
           │
    ┌──────▼──────┐
    │  Temporal   │  Conv2d(32→64, kernel 1×25)
    │  Conv + BN  │  + ELU + AvgPool(4×1) + Dropout
    └──────┬──────┘
           │  reshape → (B × 100 × 256)
    ┌──────▼──────┐
    │  BiLSTM ×2  │  128→256 hidden (bidirectional)
    │  + LayerNorm│  + 64→128 hidden (bidirectional)
    └──────┬──────┘
           │
    ┌──────▼───────────────────┐
    │  Self-Attention          │  Q/K/V projections on LSTM outputs
    │  + SE Channel Attention  │  Squeeze-Excitation (r=4)
    │  + Residual Fusion       │  context + x * channel_weights
    └──────┬───────────────────┘
           │  Global Average Pool
    ┌──────▼──────┐
    │  FC Head    │  Linear(128→256) + Dropout + Linear(256→4)
    └─────────────┘
Output: (B × 4 classes)   [1.8M parameters, 15 ms/sample inference]
```

---

## Dataset

This implementation uses the publicly available **High-Gamma Dataset**:

> Schirrmeister et al., "Deep learning with convolutional neural networks for EEG decoding and visualization," *Human Brain Mapping*, 2017.

Download: [https://github.com/robintibor/high-gamma-dataset](https://github.com/robintibor/high-gamma-dataset)

Place the data as:
```
data/
├── train/    ← .edf files for training subjects
└── test/     ← .edf files for test subjects
```

---

## Setup

```bash
git clone https://github.com/<your-username>/hybridformer-eeg.git
cd hybridformer-eeg
pip install -r requirements.txt
```

Set dataset paths via environment variables (or edit `src/config.py`):

```bash
export HG_TRAIN_DIR=/path/to/data/train
export HG_TEST_DIR=/path/to/data/test
```

---

## Usage

**Run the full LOSO experiment pipeline:**
```bash
python src/main.py
```

**Run a single fold for testing:**
```python
from src.loso import run_loso_cv
results = run_loso_cv(X, y, subjects, model_type='hybridformer', use_aug=True, run_only_fold=5)
```

**Preprocess data only:**
```python
from src.preprocessing import load_dataset_with_subjects
X, y, subjects = load_dataset_with_subjects("data/train", cache_path="cache/train.npz")
```

**Outputs** are saved to `outputs/` per experiment:
```
outputs/
├── hybridformer_aug/       ← confusion matrices + ROC curves per fold
├── hybridformer_noaug/
├── transformer_aug/
└── hybridformer_loso_results_FINAL.json
```

---

## Project Structure

```
hybridformer-eeg/
├── src/
│   ├── config.py           # Hyperparameters and environment setup
│   ├── preprocessing.py    # EEG loading, filtering, CWT feature extraction
│   ├── dataset.py          # PyTorch Dataset class + augmentation
│   ├── models.py           # EEGHybridFormer, TransformerBaseline, CNNLSTMBaseline
│   ├── training.py         # Training loop, evaluation, visualization
│   ├── loso.py             # Leave-One-Subject-Out cross-validation
│   └── main.py             # Experiment entry point
├── notebooks/
│   └── demo_inference.ipynb
├── docs/
│   └── architecture.png
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Reproducibility

All experiments use fixed seed `42` across Python, NumPy, PyTorch, and cuDNN. To reproduce the paper's LOSO results exactly:

```bash
export HG_TRAIN_DIR=/path/to/data/train
export HG_TEST_DIR=/path/to/data/test
python src/main.py
```

Training was originally performed on an NVIDIA RTX 3090. Results may vary slightly across hardware due to non-deterministic CUDA operations in certain PyTorch versions.

---

## Citation

If you use this code, please cite:

```bibtex
@article{abdelhady2026hybridformer,
  title     = {HybridFormer: Data-Efficient Deep Learning for High-Dimensional
               Spatiotemporal Classification with Application to Neural Signal Processing},
  author    = {Abdelhady, Ghada and Ghandoura, Abdulrahman and Alajmi, Abdullah and Ghazaly, Ziad},
  journal   = {IEEE Access},
  year      = {2026},
  doi       = {10.1109/ACCESS.2026.3674967}
}
```

---

## License

This work is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).  
Funded by Prince Sattam bin Abdulaziz University (PSAU/2025/01/36604).