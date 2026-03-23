# HybridFormer: Data-Efficient Deep Learning for EEG Motor Classification

[![Paper](https://img.shields.io/badge/IEEE_Access-Published_2026-blue)](https://doi.org/10.1109/ACCESS.2026.3674967)
[![Python](https://img.shields.io/badge/Python-3.8+-green)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.12+-orange)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-CC_BY_4.0-lightgrey)](https://creativecommons.org/licenses/by/4.0/)

Official implementation of the IEEE Access paper:

> **HybridFormer: Data-Efficient Deep Learning for High-Dimensional Spatiotemporal Classification with Application to Neural Signal Processing**
> Ghada Abdelhady, Abdulrahman Ghandoura, Abdullah Alajmi, Ziad Ghazaly
> *IEEE Access*, 2026 — DOI: [10.1109/ACCESS.2026.3674967](https://doi.org/10.1109/ACCESS.2026.3674967)

---

## Overview

HybridFormer is a hybrid CNN–BiLSTM–Attention architecture for **data-efficient multichannel spatiotemporal classification**, validated on high-gamma (70–150 Hz) EEG motor imagery from 128-channel recordings.

The key design principle is an **ordered integration pipeline**:
- Spatial CNN features are compressed via **4:1 squeeze-and-excitation channel attention** *before* the BiLSTM
- Learned **Q/K/V temporal self-attention** operates *after* recurrent encoding — not as a replacement for it

This differs from prior hybrids that apply attention only post-recurrence or as simple pooling, and from pure transformers that are data-hungry and fail to generalize under limited EEG training data (~1,000 trials/subject).

---

## Results

### Classification Performance

![Model Comparison Table](docs/results-table.png)

| Model | Within-Subject Acc. | Cross-Subject Acc. | Params |
|---|---|---|---|
| FBCSP + SVM | 73.2 ± 4.1% | 61.5 ± 3.8% | — |
| EEGNet | 79.6 ± 3.5% | 67.2 ± 4.2% | 0.3M |
| DeepConvNet | 81.4 ± 3.8% | 69.8 ± 3.9% | 0.9M |
| CNN-LSTM | 84.5 ± 3.2% | 73.1 ± 4.1% | 1.2M |
| BENDR (Transformer) | 82.7 ± 4.0% | 68.3 ± 4.5% | 4.2M |
| EEG-Conformer | 85.1 ± 3.4% | 72.8 ± 3.8% | 3.1M |
| **HybridFormer (ours)** | **91.2 ± 2.8%** | **78.5 ± 3.4%** | **1.8M** |

All improvements statistically significant: p < 0.001, large effect sizes (Cohen's d ≥ 1.26), Bonferroni-corrected.
HybridFormer achieves **2.3× fewer parameters** than BENDR while outperforming it by **8.5%**.

### Confusion Matrix (Within-Subject, Aggregated)

![Confusion Matrix](docs/confusion-matrix.png)

Overall accuracy: **92.6%** (2074/2240 trials). Left hand and right hand classification exceed 95%. The primary confusion is between feet (Class 2) and rest (Class 3) — neurophysiologically expected, as both involve reduced motor cortex activation relative to hand movements.

### Ablation Study

| Component Removed | Accuracy | Drop |
|---|---|---|
| Full Model | 91.2% | — |
| CNN Module | 82.5% | −8.7% |
| LSTM Module | 85.0% | −6.2% |
| Attention Mechanism | 86.9% | −4.3% |
| CNN + LSTM Only | 79.8% | −11.4% |

Every component contributes significantly. The CNN is the most critical — without it, spatial dimensionality reduction fails entirely.

---

## Architecture

![HybridFormer Architecture](docs/Model-architecture.png)

```
Input: (B × 128 channels × 400 timepoints × 4 sub-bands)
         │
  ┌──────▼──────┐
  │ Spatial CNN │  Conv2d(128→32, 128×1) + BN + ELU
  └──────┬──────┘
         │
  ┌──────▼──────┐
  │ Temporal CNN│  Conv2d(32→64, 1×25) + BN + ELU + AvgPool(4×1)
  └──────┬──────┘
         │  reshape → (B × 100 × 256)
  ┌──────▼──────┐
  │  BiLSTM ×2  │  128→256 hidden (bidirectional) + LayerNorm
  │             │  64→128 hidden (bidirectional)
  └──────┬──────┘
         │
  ┌──────▼──────────────────────┐
  │  Q/K/V Temporal Attention   │  Learned projections on LSTM outputs
  │  + SE Channel Attention     │  Squeeze-Excitation (r=4, bottleneck=32)
  │  + Residual Fusion          │  context + x * channel_weights
  └──────┬──────────────────────┘
         │  Global Average Pool
  ┌──────▼──────┐
  │   FC Head   │  Linear(128→256) + Dropout + Linear(256→4)
  └─────────────┘
Output: (B × 4 classes)
        1.8M parameters | ~847M FLOPs | 15 ms/sample inference
```

---

## Key Equations

**Sub-band Feature Extraction (CWT Log-Power)**

$$X_{c,t,b} = \log_{10}\left(\frac{1}{|S_b|} \sum_{a \in S_b} |W_c(a,t)|^2 + \varepsilon\right)$$

where $W_c(a,t)$ is the Continuous Wavelet Transform coefficient for channel $c$ at scale $a$ and time $t$, $S_b$ is the set of wavelet scales for sub-band $b$, and $\varepsilon = 10^{-10}$ prevents numerical underflow. The log-transform yields approximately Gaussian-distributed features and stabilizes gradient-based optimization.

**Temporal Self-Attention (Q/K/V on BiLSTM outputs)**

$$\mathbf{Q} = H W_Q, \quad \mathbf{K} = H W_K, \quad \mathbf{V} = H W_V$$

$$A_{\text{temp}} = \text{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}}\right)\mathbf{V}$$

where $H \in \mathbb{R}^{T' \times d}$ is the BiLSTM output, $W_Q, W_K, W_V \in \mathbb{R}^{128 \times 64}$ are learnable projections, and $d_k = 64$. Attention is applied *after* recurrent encoding, allowing the model to attend to non-local temporal dependencies already captured by the BiLSTM.

**Channel Attention (Squeeze-and-Excitation)**

$$\mathbf{z} = \text{GlobalAvgPool}(H) \in \mathbb{R}^d$$

$$\mathbf{s} = \sigma\!\left(W_2 \cdot \text{ReLU}(W_1 \mathbf{z})\right)$$

with reduction ratio $r = 4$ (bottleneck = 32 dimensions). The channel weights $\mathbf{s}$ are fused via residual: $\text{output} = A_{\text{temp}} + H \odot \mathbf{s}$.

---

## Preprocessing Pipeline

![Preprocessing Pipeline](docs/Preprocessing-pipeline.png)

Raw 128-channel EEG (500 Hz, 4-second epochs) is transformed into the model input tensor $\mathbf{X} \in \mathbb{R}^{128 \times 400 \times 4}$ through four sequential stages:

1. **Signal Cleaning**: 1 Hz high-pass (zero-phase Butterworth) + 50 Hz notch filter (4th order, Q=25, >40 dB attenuation) + average re-referencing
2. **High-Gamma Sub-band Extraction**: Four bands — 70–90, 90–110, 110–130, 130–150 Hz
3. **CWT Feature Extraction**: Complex Morlet wavelet ($f_0 = 1$ Hz, $\sigma = 1.5$), log-power computation, temporal downsampling to 100 Hz
4. **Data Augmentation** (training only, p=0.3 each): Temporal shift ±100 ms, temporal masking 10%, with strict fold-level partitioning to prevent leakage

---

## Model Interpretability

The learned attention maps correlate strongly with established motor cortex anatomy:

- **Left hand**: Highest attention on right-hemisphere channels (C4: 0.95, FC4: 0.88, CP4: 0.82) — contralateral-to-ipsilateral ratio 3.2:1, consistent with fMRI motor studies
- **Both feet**: Bilateral midline emphasis (Cz: 0.92, FCz: 0.85), reflecting supplementary motor area (SMA) involvement
- **Temporal patterns**: Dual-peak attention at motor planning (150–300 ms) and execution (800–1200 ms) — consistent with sequential premotor/M1 cortex recruitment
- **Stability**: Cosine similarity = 0.91 ± 0.03 across 5 random seeds (null: 0.12 ± 0.08), confirming patterns are genuine
- **Spatial correlation** with fMRI motor atlas: r = 0.76, p < 0.001, 78% overlap with Brodmann areas 4 (M1) and 6 (PMC)

---

## My Contribution

This repository contains the **complete technical implementation** of the paper. My responsibilities covered the full engineering and experimental pipeline:

- **EEG preprocessing**: MNE-Python integration, signal filtering, CWT-based high-gamma sub-band extraction, log-power feature computation, average referencing
- **Model implementation**: `EEGHybridFormer` (CNN + BiLSTM + SE attention + Q/K/V self-attention), `TransformerBaseline`, `CNNLSTMBaseline` in PyTorch
- **Training infrastructure**: Adam optimizer, ReduceLROnPlateau scheduler, gradient clipping, early stopping, mixed-precision support
- **Augmentation pipeline**: Temporal shifting and masking with strict fold-level partitioning to prevent data leakage
- **LOSO cross-validation**: Leave-One-Subject-Out framework with incremental saving and resume-from-checkpoint
- **Statistical analysis**: Paired t-tests, Wilcoxon signed-rank tests, Cohen's d, Bonferroni correction, 95% confidence intervals
- **Cross-dataset validation**: Generalization to BCI Competition IV 2a (22-channel) and PhysioNet (64-channel)
- **Visualization**: Per-fold confusion matrices, ROC curves, attention map analysis
- **Literature review**: EEG/BCI deep learning landscape survey; domain study of MNE-Python, high-gamma neuroscience, and state-of-the-art hybrid architectures

> The novel architecture concept was proposed by **Prof. Ghada Abdelhady**. All implementation, experimentation, debugging, and validation were my work.

---

## Acknowledgments

This work would not have been possible without the guidance and support of my collaborators and supervisors.

**Prof. Ghada Abdelhady** — Associate Professor, Center of Excellence, MSA University, Egypt.
Prof. Abdelhady conceived the HybridFormer architecture and provided continuous academic supervision throughout this research. Her 24 years of experience in AI, machine learning, cryptography, and IoT — combined with her leadership of the Center of Excellence for Projects and Entrepreneurship at MSA University — shaped the scientific direction of this work at every stage. I am deeply grateful for her mentorship, patience, and commitment to rigorous research. This paper would not exist without her.

**Dr. Abdulrahman Ghandoura** — Assistant Professor, Department of Engineering and Applied Sciences, Umm Al-Qura University, Saudi Arabia.
Dr. Ghandoura contributed expertise in signal processing and network engineering, bringing a strong theoretical perspective from his background in electrical and computer engineering. His insights into system design and applied sciences were a valuable part of this collaboration.

**Dr. Abdullah Alajmi** — Assistant Professor, Department of MIS, Prince Sattam bin Abdulaziz University, Saudi Arabia.
Dr. Alajmi served as corresponding author and secured the research funding that made this project possible. His expertise in AI for wireless systems, IoT, and NOMA, combined with his institutional support through Prince Sattam bin Abdulaziz University, were instrumental in bringing this paper to publication in IEEE Access.

This research was funded by **Prince Sattam bin Abdulaziz University**, project number PSAU/2025/01/36604.

---

## Dataset

This implementation uses the publicly available **High-Gamma Dataset**:

> Schirrmeister et al., "Deep learning with convolutional neural networks for EEG decoding and visualization," *Human Brain Mapping*, 2017.

- 14 healthy subjects (9M/5F, age 20–35)
- 128-channel EEG, 500 Hz, 4-second trials
- 4 classes: left hand, right hand, both feet, rest (~1,000 trials/subject, perfectly balanced)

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
git clone https://github.com/Ziad-ghazaly/HybridFormer-Data-Efficient-Deep-Learning-.git
cd HybridFormer-Data-Efficient-Deep-Learning-
pip install -r requirements.txt
```

Set dataset paths:

```bash
# Linux/macOS
export HG_TRAIN_DIR=/path/to/data/train
export HG_TEST_DIR=/path/to/data/test

# Windows PowerShell
$env:HG_TRAIN_DIR = "C:\path\to\data\train"
$env:HG_TEST_DIR = "C:\path\to\data\test"
```

---

## Usage

**Run the full LOSO pipeline:**
```bash
python src/main.py
```

**Run a single fold (for testing):**
```python
from src.loso import run_loso_cv
results = run_loso_cv(X, y, subjects, model_type='hybridformer', use_aug=True, run_only_fold=5)
```

**Preprocess only:**
```python
from src.preprocessing import load_dataset_with_subjects
X, y, subjects = load_dataset_with_subjects("data/train", cache_path="cache/train.npz")
```

If the pipeline is interrupted, it resumes automatically from the last completed fold.

---

## Project Structure

```
hybridformer-eeg/
├── src/
│   ├── config.py           # Hyperparameters and environment setup
│   ├── preprocessing.py    # EEG loading, filtering, CWT feature extraction
│   ├── dataset.py          # PyTorch Dataset + EEGAugmenter
│   ├── models.py           # EEGHybridFormer, TransformerBaseline, CNNLSTMBaseline
│   ├── training.py         # Training loop, evaluation, per-fold visualization
│   ├── loso.py             # Leave-One-Subject-Out cross-validation
│   └── main.py             # Experiment entry point + statistical comparisons
├── notebooks/
│   └── demo_inference.ipynb
├── docs/
│   ├── Model-architecture.png
│   ├── Preprocessing-pipeline.png
│   ├── confusion-matrix.png
│   └── results-table.png
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Reproducibility

All experiments use fixed seed `42` across Python, NumPy, PyTorch, and cuDNN (`deterministic=True`). Training was performed on an NVIDIA RTX 3090.

```bash
export HG_TRAIN_DIR=/path/to/data/train
export HG_TEST_DIR=/path/to/data/test
python src/main.py
```

---

## Citation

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