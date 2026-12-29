# Student Dropout Prediction

Student outcome prediction using the `students_dropout_academic_success`
dataset (4,424 records). The project is published in two versions on separate
branches. Both versions use the same notebook file, `Student_Dropout.ipynb`;
check out the branch you want and run it.

## Versions

| Version | Branch | Description |
|---|---|---|
| **v1** | `main` | Initial baseline: original 3-class task, original models, **no feature scaling**. |
| **v2** | `v2-scaled` | Binary Graduate vs. Dropout task with leakage-free `StandardScaler` pipelines, a convergence check, 5-fold CV comparison and precision analysis. |

## Files

| File | Description |
|---|---|
| `Student_Dropout.ipynb` | Notebook (v1 on `main`, v2 on `v2-scaled`) |
| `students_dropout_academic_success.csv` | Source dataset |
| `ML_StudentDropoutPredictML_Proposal.pdf` | Project proposal |
| `README.md` | This document |

## Scaling adjustment (`v2-scaled` branch)

The raw predictors sit on very different ranges: grades run from 95 to 190,
age from 17 to 70, binary flags are 0/1, and GDP is roughly −4 to 3.5. Models
that use distances or weighted sums are therefore sensitive to feature scale.

- **Logistic Regression and KNN** are wrapped in a `Pipeline` with
  `StandardScaler`. The scaler is fitted only on each training fold during
  5-fold stratified cross-validation, so no information leaks from the
  validation fold.
- **Random Forest** is left unscaled because tree splits depend on the order
  of values, not their magnitude.
- Scaling also fixes Logistic Regression convergence: the unscaled solver
  reaches the 2,000-iteration cap and emits a convergence warning, while the
  scaled solver converges in about 35 iterations.

## Precision gain from scaling (`v2-scaled` branch)

Mean precision from 5-fold stratified cross-validation (random_state = 42).
The task is binary: `Dropout = 0`, `Graduate = 1`. Δ is the scaled value minus
the unscaled value in percentage points.

| Feature set | Model | Dropout precision (unscaled → scaled) | Δ | Graduate precision (unscaled → scaled) | Δ |
|---|---|---:|---:|---:|---:|
| All features | Logistic Regression | 91.94% → 92.91% | +0.97 | 89.89% → 90.17% | +0.28 |
| All features | KNN (k=7) | 75.76% → 92.77% | **+17.01** | 76.53% → 82.31% | **+5.78** |
| All features | Random Forest | 92.38% → 92.39% | +0.01 | 89.58% → 89.61% | +0.03 |
| Enrollment-only | Logistic Regression | 76.10% → 76.12% | +0.02 | 75.03% → 75.13% | +0.10 |
| Enrollment-only | KNN (k=7) | 57.39% → 72.62% | **+15.23** | 67.43% → 75.44% | **+8.01** |
| Enrollment-only | Random Forest | 75.27% → 75.25% | −0.02 | 77.26% → 77.32% | +0.06 |

**Key point:** the precision gain is concentrated in KNN. Unscaled, the
large-range grade columns dominate the Euclidean distance, so neighbours are
chosen mostly by grade scale rather than by overall similarity. After scaling,
KNN's Dropout precision improves by **17.0 points** with all features and
**15.2 points** with enrollment-only features. Random Forest barely moves,
confirming that tree-based splits are invariant to rescaling. Logistic
Regression gains less precision but becomes numerically stable, and its
all-feature Dropout precision rises by about 1 point.

## Final model (`v2-scaled` branch)

The final model is chosen by 5-fold CV ROC-AUC from the properly preprocessed
candidates. Scaled Logistic Regression wins (CV ROC-AUC 0.9534) and is
evaluated once on a held-out 20% test set:

| Metric | Value |
|---|---:|
| Accuracy | 91.46% |
| Precision (Graduate) | 90.25% |
| Precision (Dropout) | 93.70% |
| Recall (Graduate) | 96.38% |
| F1 (Graduate) | 93.22% |
| ROC-AUC | 0.9515 |

## Reproducing

```bash
# Version 1: non-scaled baseline
git checkout main
jupyter notebook Student_Dropout.ipynb

# Version 2: scaled pipelines
git checkout v2-scaled
jupyter notebook Student_Dropout.ipynb
```

Run all cells. Dependencies: `pandas`, `numpy`, `matplotlib`, `seaborn`,
`scikit-learn`. All random states are fixed, so results are reproducible.
