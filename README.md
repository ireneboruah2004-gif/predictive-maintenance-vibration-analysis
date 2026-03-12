# Predictive Maintenance Using Vibration Analysis

> Machine-learning pipeline for detecting bearing faults from vibration signals — built entirely in **MATLAB** with **zero external toolboxes**.

![MATLAB](https://img.shields.io/badge/MATLAB-R2020b+-orange?logo=mathworks)
![License](https://img.shields.io/badge/License-MIT-blue)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

---

## Problem Statement

Unplanned machine downtime caused by bearing failures is a major cost driver in manufacturing. This project demonstrates a **vibration-based predictive maintenance** system that classifies bearing health into three conditions using sensor data:

| Class | Description |
|-------|-------------|
| **Normal** | Healthy bearing — shaft harmonics + low noise |
| **Inner-Race Fault** | Amplitude-modulated fault at BPFI ≈ 162 Hz |
| **Outer-Race Fault** | Periodic impulses at BPFO ≈ 107 Hz |

## Key Features

- **No toolbox dependencies** — every algorithm (k-NN, Decision Tree, PCA, Kurtosis, FFT filtering) is implemented from scratch
- **14 time-domain & frequency-domain features** extracted per signal
- **Multiple classifier comparison** — k-NN (k=3,5,7) and Decision Tree with 5-fold CV
- **End-to-end pipeline** — data generation → preprocessing → feature extraction → training → evaluation → prediction
- **Publication-quality plots** — confusion matrix, PCA scatter, model comparison chart, signal visualisation

## Project Structure

```
├── main.m                     # Entry point — runs the full 7-step pipeline
├── generateSyntheticData.m    # Generates labelled vibration signals
├── preprocessSignal.m         # Band-pass filtering & Z-score normalisation
├── extractFeatures.m          # 14 time & frequency domain features
├── trainModel.m               # k-NN classifier (custom implementation)
├── evaluateModel.m            # 5-fold CV, confusion matrix, metrics
├── predictCondition.m         # Classify a single new signal
├── compareModels.m            # Compare k-NN vs Decision Tree
├── utils/
│   ├── calcKurtosis.m         # Kurtosis (no Statistics Toolbox)
│   ├── calcSkewness.m         # Skewness (no Statistics Toolbox)
│   ├── calcBandpower.m        # Band power (no Signal Processing Toolbox)
│   ├── calcPCA.m              # PCA via SVD (no Statistics Toolbox)
│   ├── knnPredict.m           # k-Nearest Neighbours classifier
│   ├── buildDecisionTree.m    # CART Decision Tree (Gini impurity)
│   └── decisionTreePredict.m  # Decision Tree prediction
├── data/                      # Generated signals & feature CSVs
├── models/                    # Saved trained models (.mat)
└── results/                   # Figures, metrics CSVs
```

## Pipeline Overview

```
Raw Vibration Signals
        │
        ▼
┌─────────────────────┐
│  1. Data Generation  │  900 signals (300/class) — synthetic bearing model
└────────┬────────────┘
         ▼
┌─────────────────────┐
│  2. Preprocessing    │  DC removal → Band-pass filter → Z-score
└────────┬────────────┘
         ▼
┌─────────────────────┐
│  3. Feature Extraction│  14 features: RMS, Kurtosis, Crest Factor,
│                       │  Spectral Entropy, Peak Frequency, etc.
└────────┬────────────┘
         ▼
┌─────────────────────┐
│  4. Model Training   │  k-NN classifier (k=5, Euclidean distance)
└────────┬────────────┘
         ▼
┌─────────────────────┐
│  5. Evaluation       │  5-fold CV, Confusion Matrix, Precision/Recall/F1
└────────┬────────────┘
         ▼
┌─────────────────────┐
│  6. Prediction Demo  │  Classify an unseen test signal
└────────┬────────────┘
         ▼
┌─────────────────────┐
│  7. Model Comparison │  k-NN (k=3,5,7) vs Decision Tree
└─────────────────────┘
```

## Features Extracted

| # | Feature | Domain | Description |
|---|---------|--------|-------------|
| 1 | RMS | Time | Overall vibration energy level |
| 2 | Peak | Time | Maximum absolute amplitude |
| 3 | Crest Factor | Time | Peak / RMS ratio (spikiness) |
| 4 | Kurtosis | Time | Tailedness — high values indicate impulses |
| 5 | Skewness | Time | Signal asymmetry |
| 6 | Std Dev | Time | Amplitude spread |
| 7 | Shape Factor | Time | RMS / mean absolute value |
| 8 | Impulse Factor | Time | Peak / mean absolute value |
| 9 | Mean Frequency | Freq | Spectral center of gravity |
| 10 | Median Frequency | Freq | Frequency splitting power 50/50 |
| 11 | Band Power | Freq | Energy in 500–5000 Hz band |
| 12 | Spectral Kurtosis | Freq | Peakedness of frequency spectrum |
| 13 | Peak Frequency | Freq | Dominant frequency component |
| 14 | Spectral Entropy | Freq | Spectral randomness/disorder |

## Quick Start

```matlab
cd 'path/to/this/project'
main
```

The pipeline takes ~1–2 minutes and saves all outputs automatically.

## Sample Results

After running the pipeline, check `results/` for:

| Output | Description |
|--------|-------------|
| `confusion_matrix.png` | Annotated confusion matrix heatmap |
| `pca_scatter.png` | 2D PCA projection of feature space |
| `feature_barcharts.png` | Top discriminative features per class |
| `demo_signal.png` | Time-domain signal + frequency spectrum |
| `model_comparison.png` | Accuracy/Precision/Recall/F1 bar chart |
| `classification_metrics.csv` | Per-class precision, recall, F1-score |
| `model_comparison.csv` | All models compared side by side |

## Algorithms Implemented from Scratch

| Algorithm | File | Technique |
|-----------|------|-----------|
| k-Nearest Neighbours | `utils/knnPredict.m` | Euclidean distance, majority voting |
| Decision Tree (CART) | `utils/buildDecisionTree.m` | Gini impurity, recursive splitting |
| PCA | `utils/calcPCA.m` | Singular Value Decomposition |
| Band-pass Filter | `preprocessSignal.m` | FFT-based brick-wall filter |
| Kurtosis / Skewness | `utils/calcKurtosis.m` | Central moment formulas |
| Band Power | `utils/calcBandpower.m` | FFT power spectral density |

## Requirements

- **MATLAB R2020b** or later (base installation only)
- **No toolboxes required**

## Future Work

- Real-world dataset integration (CWRU Bearing Dataset)
- Deep learning approach (1D-CNN on raw signals)
- Remaining Useful Life (RUL) regression
- Real-time streaming classification

## Author

Built as a signal processing & machine learning portfolio project.

## License

MIT License — see [LICENSE](LICENSE) file.
