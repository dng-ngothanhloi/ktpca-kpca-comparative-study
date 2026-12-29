# Glossary

This glossary defines the precise meaning of key terms used throughout
the project.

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

## KTPCA (Kernel-Based PCA)

A dimensionality reduction method researched and defined by PGS.TS Đỗ Văn Thành.

KTPCA applies kernel functions to **columns (variables)** of the data matrix
\(\mathbf{X}\in\mathbb{R}^{m\times n}\), producing a kernel matrix
\(\mathbf{K}\in\mathbb{R}^{n\times n}\). The letter T emphasises that the method
does not rely on the kernel trick used by KPCA. KTPCA is not restricted to
time series; it reduces any multivariate matrix.

- **Full name**: Kernel-Based PCA
- **Kernel entities**: columns of \(\mathbf{X}\)
- **Kernel matrix**: \(\mathbf{K}\in\mathbb{R}^{n\times n}\)
- **Factor scores**: \(\boldsymbol{\Omega}=\mathbf{X}_c\mathbf{E}\)
- **Out-of-sample**: the same training mean and loading matrix \(\mathbf{E}\)

---

## ρ² (Kernel Scale Estimator)

A data-dependent estimator of kernel scale computed from training data.

ρ² is:
- estimated on the training prefix only
- method-specific (KPCA vs KTPCA)

ρ² is NOT a fixed kernel hyperparameter and MUST NOT be computed on the full sample.

---

## CER (Cumulative Eigenvalue Ratio)

The screening criterion used to select the retained dimension \(d\):

\[
\mathrm{CER}(d)=\frac{\sum_{i=1}^{d}\lambda_i}{\sum_{i=1}^{n}\lambda_i}.
\]

\(d\) is the smallest index whose CER reaches the fixed threshold (0.75 or 0.95).
Under the inner-product kernel PL1, KPCA and KTPCA recover the PCA spectrum,
so CER coincides with the cumulative explained-variance ratio of PCA.
CER thresholds are fixed and are not searched.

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
