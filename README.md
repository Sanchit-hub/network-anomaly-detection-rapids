# 🛡️ Network Intrusion Detection System
### GPU-Accelerated ML Pipeline with Edge Deployment via ONNX

> Detect network anomalies at scale — trained on millions of records using NVIDIA RAPIDS, exported as a lightweight ONNX model for edge inference.

---

## 📌 Overview

This project builds an end-to-end **Network Intrusion Detection System (NIDS)** using GPU-accelerated machine learning. It ingests raw network traffic data, preprocesses it entirely on the GPU, trains a Random Forest classifier, evaluates it with full metrics, and exports two ONNX models — one full-size and one compressed for edge deployment.

---

## 🚀 Pipeline at a Glance

```
Raw CSVs (Kaggle)
    │
    ▼
[GPU Loading] cuDF — 8 CSVs concatenated
    │
    ▼
[Preprocessing] Label Encoding → MinMax Scaling → PCA (95% variance)
    │
    ▼
[Training] cuML Random Forest (100 trees, depth 16)
    │
    ▼
[Evaluation] Accuracy · F1 · AUC-ROC · Classification Report
    │
    ├──▶ anomaly_detector.onnx       (full model)
    └──▶ anomaly_detector_edge.onnx  (compressed, edge-ready)
              │
              ▼
        [Edge Inference Benchmark] ~sub-ms per sample
```

---

## 🧰 Tech Stack

| Layer | Tools |
|---|---|
| Data Ingestion | `kagglehub`, `cuDF` |
| Preprocessing | `cuML` (LabelEncoder, MinMaxScaler, PCA) |
| Training | `cuML` RandomForestClassifier |
| Evaluation | `scikit-learn` (F1, AUC-ROC, classification_report) |
| Export | `skl2onnx`, `onnx` |
| Inference | `onnxruntime` |
| GPU Backend | NVIDIA RAPIDS (CUDA 12) |

---

## 📦 Installation

```bash
# GPU-accelerated RAPIDS stack
pip install kagglehub cudf-cu12 cuml-cu12 \
    --extra-index-url=https://pypi.nvidia.com

# ML + ONNX stack
pip install onnx onnxruntime scikit-learn pandas numpy skl2onnx
```

> **Requires:** NVIDIA GPU with CUDA 12, Python 3.10+

---

## 📊 Dataset

**[Network Intrusion Dataset](https://www.kaggle.com/datasets/chethuhn/network-intrusion-dataset)** — sourced via KaggleHub.

- 8 CSV files loaded and concatenated into a single GPU DataFrame
- Features: network flow statistics (packet counts, byte counts, flags, durations, etc.)
- Target: `Label` column — multiclass (BENIGN + various attack types)

---

## 🔬 Methodology

### Preprocessing (GPU)
- Strip whitespace from column names
- Drop `inf` / `NaN` values
- Label-encode the target column
- Select numeric features only → cast to `float32`
- MinMax scale all features
- PCA: auto-select components retaining **95% of variance**

### Training
- `cuML` RandomForestClassifier — 100 estimators, max depth 16
- 80/20 train-test split

### Evaluation
- Accuracy, weighted F1, weighted AUC-ROC
- Full per-class classification report

### ONNX Export & Compression

| Model | Estimators | Max Depth | Use Case |
|---|---|---|---|
| `anomaly_detector.onnx` | 100 | 16 | Full accuracy |
| `anomaly_detector_edge.onnx` | 25 | 8 | Edge / resource-constrained |

> Compression is achieved by reducing tree count and depth — the primary size lever for Random Forest ONNX models.

---

## ⚡ Edge Inference

Benchmarked using `onnxruntime` on 1000 samples:

```
Inference on 1000 samples: ~X ms
Avg latency per sample   : ~X ms   (sub-millisecond)
```

The edge model is suitable for deployment on low-power devices where GPU acceleration is unavailable.

---

## 📁 Output Files

```
anomaly_detector.onnx        ← Full model (high accuracy)
anomaly_detector_edge.onnx   ← Compressed model (edge deployment)
```

---

## ⚠️ Known Fixes Applied

A few non-obvious bugs were resolved during development:

- **cuDF → NumPy conversion**: `.to_numpy()` must be used for cuDF DataFrames; `cp.asnumpy()` only works for raw CuPy arrays.
- **cuML PCA n_components**: Must be an integer — a probe PCA is first run to find the right component count for 95% variance, then a second PCA is run with that integer.
- **predict_proba output**: cuML's `predict_proba` returns a cuDF DataFrame, not a CuPy array, so `.to_numpy()` is needed before passing to sklearn metrics.

---

## 📝 Project Structure

```
ADS_Project2.ipynb           ← Main notebook (all cells)
anomaly_detector.onnx        ← Generated after running Cell 7
anomaly_detector_edge.onnx   ← Generated after running Cell 8
README.md                    ← This file
```

---

## 🏫 Context

Built as **Project 2** for an Advanced Data Structures / Applied Data Science course, demonstrating GPU-accelerated ML pipelines and edge-deployable model compression.
