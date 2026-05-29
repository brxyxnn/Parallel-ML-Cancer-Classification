# Parallel Cancer Classification Pipeline

A machine learning system that trains four classifiers on a high-dimensional gene expression dataset, implemented three ways: MPI, Python multiprocessing, and Numba JIT, in order to evaluate real-world parallelization tradeoffs across performance, accuracy, and practicality.

Built for CS 4328 (Parallel Computing) at the University of Houston-Downtown.

---

## Overview

The goal was not just to make ML training faster, but to understand *when* and *why* each parallelization strategy is the right tool. The same four classifiers were trained on the same dataset using three fundamentally different approaches, then benchmarked on wall-clock time, CPU utilization, and accuracy.

**Dataset:** `Data11tumors.csv` — 174 samples, 12,533 gene expression features, 11 tumor type classes

**Classifiers:** Logistic Regression, Decision Tree, SVM (RBF kernel), Random Forest

---

## Results

### Accuracy

| Classifier | MPI (%) | Multiprocessing (%) | Numba (%) | Best |
|---|---|---|---|---|
| Logistic Regression | 85.71 | 85.71 | **91.43** | Numba |
| Random Forest | 74.29 | **77.14** | 74.29 | Multiprocessing |
| Decision Tree | 62.86 | **71.43** | 65.71 | Multiprocessing |
| SVM | **68.57** | **68.57** | 65.71 | MPI / Multiprocessing |

The Numba version's accuracy improvement on Logistic Regression (85.71% → 91.43%) came from its `@njit(parallel=True)` preprocessing step, which normalized all 12,533 features to a 0–1 range across CPU cores in parallel. Logistic regression is sensitive to feature scale — when gene expression values span wildly different ranges, some features dominate the decision boundary unfairly. Normalization corrects this.

### Wall-Clock Time

| Classifier | MPI (s) | Multiprocessing (s) | Numba (s) | Fastest |
|---|---|---|---|---|
| Logistic Regression | **0.955** | 1.009 | 1.311 | MPI |
| Random Forest | **1.492** | 1.658 | 0.947* | Numba |
| Decision Tree | 1.807 | 1.552 | **1.348** | Numba |
| SVM | **3.286** | 4.139 | 3.739 | MPI |

*Note: Numba classifiers ran sequentially (not in parallel). The Numba preprocessing step added 2.409s including one-time JIT compilation overhead — this cost would not repeat on subsequent runs once the function is cached.*

---

## Three Approaches

### MPI (`cancer_classification_mpi.py`)
Distributes each classifier to a separate MPI rank, running all four truly simultaneously across independent processes. This is an *embarrassingly parallel* problem — no inter-rank message passing required during training, so overhead is minimal.

**Why it's fastest:** Each MPI rank is a fully independent process with low spawn overhead and no coordination cost during training.

### Python Multiprocessing (`cancer_classification_multiprocessing.py`)
Spawns a separate `Process` for each classifier, collecting results through a shared `Queue`.

**Why it's slightly slower than MPI:** Python's `multiprocessing` module has higher process spawn overhead than MPI, and the `Queue` used to return results adds serialization cost. That said, multiprocessing requires no special installation or launch commands — it's the most practical choice for single-machine parallelism.

### Numba JIT (`cancer_classification_numba.py`)
Runs classifiers sequentially but applies a `@njit(parallel=True)` preprocessing function that normalizes all 12,533 features across CPU cores simultaneously using `prange`.

**Key insight:** For this dataset, preprocessing quality matters more than training parallelism. The normalization Numba enables resulted in the biggest accuracy gain of any approach.

```python
@njit(parallel=True)
def normalize(X):
    result = np.empty_like(X)
    for i in prange(X.shape[1]):  # parallel loop over 12,533 features
        col = X[:, i]
        min_val = col.min()
        max_val = col.max()
        range_val = max_val - min_val
        if range_val == 0:
            result[:, i] = 0.0
        else:
            result[:, i] = (col - min_val) / range_val
    return result
```

---

## Key Takeaway

Each approach has a distinct use case:

| Approach | Best when... |
|---|---|
| **MPI** | Maximum performance, cluster-scale deployment, running multiple independent workloads simultaneously |
| **Multiprocessing** | Local development, single-machine parallelism, no special setup required |
| **Numba** | Bottleneck is numerical preprocessing, not model training; dataset benefits from normalization |

For a dataset with far more features than samples (12,533 features, 174 samples), preprocessing quality ended up mattering as much as parallelization strategy — a finding that only emerged from implementing and comparing all three approaches.

---

## How to Run

### Requirements

```bash
pip install pandas numpy scikit-learn numba mpi4py
```

### Multiprocessing version
```bash
python cancer_classification_multiprocessing.py
```

### Numba version
```bash
python cancer_classification_numba.py
```

### MPI version
```bash
mpiexec -n 4 python cancer_classification_mpi.py
```

> **Note:** Update the CSV path in each script to point to your local copy of `Data11tumors.csv`.

---

## Files

| File | Description |
|---|---|
| `cancer_classification_multiprocessing.py` | Multiprocessing implementation using `Process` and `Queue` |
| `cancer_classification_numba.py` | Numba JIT implementation with parallel preprocessing |
| `cancer_classification_mpi.py` | MPI implementation using `mpi4py` (if available) |
| `Data11tumors.csv` | Gene expression dataset — 174 samples, 12,533 features, 11 tumor classes |

---

## Tech Stack

Python · MPI (mpi4py) · Multiprocessing · Numba · Scikit-learn · NumPy · Pandas

---

*Built as a course project for CS 4328 (Parallel Computing) at the University of Houston-Downtown.*
