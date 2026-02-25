# Banknote Authentication — ML Challenge 1

> **Course:** Introduzione al Machine Learning — A.A. 2025/2026  
> **Author:** Alessio Flego  
> **Dataset:** [UCI Banknote Authentication](https://archive.ics.uci.edu/dataset/267/banknote+authentication)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nickplas/Intro_to_ML_25-26/blob/main/challenges/challenge-one.ipynb)

---

## Project Overview

A full machine learning pipeline applied to the **Banknote Authentication** dataset. The task is binary classification: distinguish genuine banknotes from forged ones using features extracted via Wavelet Transform from 400×400 grayscale images.

The project is structured in four parts:

| Part | Topic |
|------|-------|
| 1 | Data Loading & Preprocessing |
| 2 | Unsupervised Learning (PCA, k-Means, t-SNE, DBSCAN) |
| 3 | Supervised Learning (Logistic Regression, Decision Tree, Naive Bayes, k-NN) |
| 4 | Proposed Improvements (Random Forest, DT Pruning, NB Threshold Tuning) |

---

## Dataset

The dataset contains **1372 samples** with 4 continuous features and a binary label:

| Feature | Description |
|---------|-------------|
| `variance` | Variance of Wavelet Transformed image |
| `skewness` | Skewness of Wavelet Transformed image |
| `curtosis` | Curtosis of Wavelet Transformed image |
| `entropy` | Entropy of the image |
| `class` | 0 = Genuine, 1 = Forged |

Class distribution: **762 genuine (55.5%)** / **610 forged (44.5%)**

---

## Results Summary

### Supervised Learning — Test Set (372 samples)

| Model | Accuracy | Precision | Recall | F1 | AUC | FN |
|-------|----------|-----------|--------|----|-----|----|
| **k-NN Distance** | **0.9973** | 0.9940 | **1.0000** | **0.9970** | 0.9975 | **0** |
| Random Forest | 0.9892 | — | 1.0000 | — | **0.9996** | **0** |
| Logistic L2 | 0.9892 | **0.9939** | 0.9818 | 0.9878 | **0.9997** | 3 |
| Decision Tree | 0.9758 | 0.9588 | 0.9879 | 0.9731 | 0.9800 | 2 |
| Naive Bayes | 0.8360 | 0.8421 | 0.7758 | 0.8076 | 0.9405 | 37 |

> **Best model overall:** k-NN with distance weights — achieves **zero false negatives**, which is the critical metric in fraud detection contexts.

### Key Findings

- **Scaling is necessary:** features span very different ranges; StandardScaler (fit on train only) prevents data leakage and ensures fair distance/regularization behavior.
- **Data ordering matters:** the original dataset is sorted by class; shuffling + stratified split are essential to avoid degenerate CV folds.
- **PCA** (87% variance in 2 components) shows the classes are **not linearly separable** in the projected space — explaining why non-linear models (k-NN, DT) outperform Logistic Regression.
- **t-SNE** reveals the classes are intrinsically well-separated but with complex boundaries (trustworthiness = 0.9987).
- **k-Means** (ARI ≈ 0) and **DBSCAN** (ARI ≈ 0.007) fail to recover the true class structure — the class boundaries do not align with density or geometric clusters.
- **Naive Bayes** underperforms due to violated Gaussian assumptions on `curtosis` and `entropy`.
- **Random Forest** eliminates false negatives compared to a single Decision Tree, with stable feature importances across estimators.

---

## Repository Structure

```
banknote-authentication-ml/
│
├── ML_banknotes_project.py     # Full pipeline: preprocessing, unsupervised & supervised learning
└── README.md
```

---

## Requirements

```bash
pip install numpy pandas matplotlib seaborn scikit-learn scipy
```

Python 3.8+ recommended.

---

## How to Run

```bash
# Clone the repository
git clone https://github.com/AleFle/banknote-authentication-ml.git
cd banknote-authentication-ml

# Install dependencies
pip install numpy pandas matplotlib seaborn scikit-learn scipy

# Run the full pipeline
python ML_banknotes_project.py
```

The script will automatically download the dataset from the UCI repository and produce all plots and metrics shown in the report.

---

## Parts Breakdown

### Part 1 — Data Preprocessing
- Descriptive statistics and EDA (histograms, boxplots per class)
- Justification for StandardScaler
- Detection of class ordering issue → shuffle + stratified split
- Train/test split: **1000 / 372 samples**

### Part 2 — Unsupervised Learning
- **PCA Scree Plot** — PC1 (54.96%) + PC2 (32.02%) = 87% explained variance
- **PCA 2D Projection** — overlapping classes, non-linear boundary
- **k-Means (k=2)** — ARI = 0.009, clusters do not match true labels
- **t-SNE** — excellent separation (trustworthiness = 0.9987, KL = 0.3278)
- **DBSCAN** — parameter sweep over ε and min_samples; best silhouette = 0.462

### Part 3 — Supervised Learning
- **Logistic Regression** (L1, L2, Elastic Net) with C sweep via 5-fold CV
- **Decision Tree** with custom ID3 implementation and sklearn comparison; depth tuning
- **Gaussian Naive Bayes** with Gaussian assumption diagnostics
- **k-NN** with uniform and distance weights; decision boundary visualization
- Full comparison: accuracy, precision, recall, F1, AUC, confusion matrices, learning curves

### Part 4 — Improvements
- **Random Forest** (n_estimators=100): FN = 0, AUC = 0.9996
- **DT Pruning** (pre- and post-pruning via cost-complexity): FN reduced to 1
- **NB Threshold Tuning** (threshold = 0.1811): FN reduced from 37 → 10 (−73%)

---

## License

This project was developed for academic purposes as part of the *Introduzione al Machine Learning* course.
