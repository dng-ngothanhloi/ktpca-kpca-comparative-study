# Glossary

This glossary defines the precise meaning of key terms used throughout
the project to prevent ambiguity, misinterpretation, or unintended
optimization by AI agents or human developers.

---

## Dimensionality Reduction (DR)

A representation of the observed matrix in fewer coordinates.
This tree evaluates that representation intrinsically: variance
concentration, geometry, and local neighbourhoods. DR is not tuned
against any external score.

---

## Kernel (PL1–PL3, GA1–GA3)

A fixed hypothesis about the geometry of the data in feature space.

Each kernel variant represents a distinct scientific assumption and
MUST NOT be tuned, extended, or replaced without updating governance.

---

## Kernel Space

The entity space on which kernel distances are computed.

- KPCA: observation (row) space
- KTPCA: variable-time (column) space

This distinction is non-negotiable.

---

## KTPCA (KTPCA: Kernel-based Time-series PCA/ Kernel-based Variable PCA)

A dimensionality reduction method researched and defined by PGS.TS Đỗ Văn Thành.

KTPCA applies kernel functions to **columns (features/variables)** of the data matrix,
producing a kernel matrix K ∈ ℝ^{n×n} where n = number of variables. This is the
core distinction from KPCA, which kernelizes rows (observations).

- **Full name**: Kernel Trick Variable Principal Component Analysis
- **Kernel entities**: columns of X (features treated as vectors over time)
- **Kernel matrix**: K ∈ ℝ^{n×n} (n = number of variables)
- **Factor scores**: Z = X_c · V_{N1} where V_{N1} = first N1 eigenvectors
- **Out-of-sample**: Z_test = (X_test − μ_train) · W_train

Source: KTPCA_Mathematical-And-Algorithms.md (PGS.TS Đỗ Văn Thành)

---

## ρ² (Kernel Scale Estimator)

A data-dependent estimator of kernel scale computed from training data.

ρ² is:
- estimated on the training prefix only
- method-specific (KPCA vs KTPCA)

ρ² is NOT a fixed kernel hyperparameter and MUST NOT be computed on the full sample.

---

## CEV/CER (Cumulative Explained Variance/Cumulative Eigenvalue Ratio)

A descriptive intrinsic criterion used to select latent dimensionality.

CEV/CER thresholds are fixed and MUST NOT be searched.

---

## Intrinsic Evaluation

Evaluation of the reduced representation itself: how much variance it
keeps, how well distances and neighbourhoods survive, and how the
spectrum decays.

---

## Nyström Approximation

A governed kernel approximation applied symmetrically across methods
to enable scalability while preserving fairness.

---

## Artifact-First Execution

Run artifacts are the primary outputs. A result is valid only when the
spectrum, the retained dimension, and the intrinsic metrics are written
to disk.

---
