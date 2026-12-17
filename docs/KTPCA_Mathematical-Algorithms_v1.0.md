# Layer A DR Specification — KPCA and KTPCA Protocol (v1.0)

**Document:** KTPCA / KPCA mathematical algorithms and implementation protocol  
**Layer:** Layer A — intrinsic dimensionality reduction  
**Version:** 1.0 (English; notation and section numbering corrected)

This document is the governed protocol for the Layer A comparison of KPCA and KTPCA. It is the specification that the public R and Python implementations must follow.

---

## 1. Scope

This protocol defines the **implementation rules** for:

- **KPCA** — Kernel Principal Component Analysis
- **KTPCA** — Kernel-based Transform Principal Component Analysis

in **Layer A — Intrinsic Dimensionality Reduction Evaluation**.

Objectives:

- reproducibility of the spectral representation;
- a fair comparison between KPCA and KTPCA (same kernels, same CEV grid, same train-prefix split, same scaling);
- two operating modes: **paper-lineage replication** and **full-spectrum exploratory analysis**.

---

## 2. Notation

Let

$$\mathbf{X} \in \mathbb{R}^{m \times p}$$

denote the data matrix after the target and date columns have been removed.

| Symbol | Meaning |
|--------|---------|
| \(m\) | number of observations (rows) |
| \(p\) | number of variables / features (columns) |
| \(\mathbf{x}_i^\top\) | \(i\)-th row of \(\mathbf{X}\) (one observation) |
| \(\mathbf{X}_{:j}\) | \(j\)-th column of \(\mathbf{X}\) (one variable) |
| \(\boldsymbol{\mu} \in \mathbb{R}^{p}\) | column-wise mean, estimated on the training block only |
| \(d\) | number of retained components at a CEV threshold |
| \(\rho^2\) | data-dependent Gaussian scale (not a free kernel hyperparameter) |
| \(\gamma\) | Gaussian kernel coefficient, \(\gamma = 1/(2\rho^2_{\mathrm{expected}})\) |

Aliases used in some older notes: \(T \equiv m\) (time / sample count), \(N \equiv p\) (variable count), \(M \equiv m\). This document uses \(m\) and \(p\) only.

**Kernel construction spaces are method-specific and must not be swapped:**

| Method | Kernel space | Gram matrix |
|--------|----------------|-------------|
| KPCA | observation space (rows) | \(K \in \mathbb{R}^{m \times m}\) |
| KTPCA | variable space (columns) | \(K \in \mathbb{R}^{p \times p}\) |

---

## 3. Global principles

### 3.1 Fair comparison

On a given dataset, KPCA and KTPCA share:

- the same train-prefix split;
- the same train-only scaling;
- the same kernel family \(\{\mathrm{PL1},\mathrm{PL2},\mathrm{PL3},\mathrm{GA1},\mathrm{GA2},\mathrm{GA3}\}\);
- the same CEV thresholds;
- the same \(\rho^2\) estimator class (but \(\rho^2\) is computed in the method’s own kernel space).

No hyperparameter search is permitted. Nyström, when used, is applied under a FAIR policy (same activation rule for KPCA and KTPCA).

### 3.2 What Layer A measures

Layer A evaluates the **intrinsic** reduced representation:

- variance concentration (eigenvalues, CEV, \(d\) at each threshold);
- geometry preservation (distance correlations, RV, MDS stress);
- local neighbourhood preservation (trustworthiness);
- eigenspectrum behaviour.

### 3.3 No leakage

Every quantity below is estimated on the training prefix only:

- column means and scaling parameters;
- \(\rho^2\) and \(\gamma\);
- Nyström landmarks;
- the DR basis.

---

## 4. Preprocessing

```yaml
dr:
  preprocessing:
    scaling:
      enabled: true | false
      method: none | standard | minmax | mean_center
```

| Method | Definition | Typical use |
|--------|------------|-------------|
| `none` | identity | paper-lineage raw replication |
| `mean_center` | subtract the **train** column mean | current Layer A lock for the ten NEW_WAY datasets |
| `standard` | train z-score (mean and standard deviation) | sensitivity / modern protocol |
| `minmax` | train min–max | optional; not the Layer A default |

Scaling is fitted on the training block and applied to the test block. There is no shuffle.

### 4.1 KPCA preprocessing

- **Raw mode** (`scaling: none`): do not mean-center \(\mathbf{X}\) by hand before `kernlab::kpca` / `sklearn.KernelPCA`.
- Kernel centering in feature space is performed **inside** the KPCA solver.
- Manual centering of \(\mathbf{X}\) on top of kernel centering would change the paper-lineage raw protocol.

### 4.2 KTPCA preprocessing

KTPCA **requires** column mean-centering, using the training mean:

$$\mathbf{X}_c = \mathbf{X} - \mathbf{1}_m \boldsymbol{\mu}^\top, \qquad
\mu_j = \frac{1}{m}\sum_{i=1}^{m} X_{ij}, \quad j = 1,\ldots,p.$$

If a dataset scaler already mean-centers, this step is algebraically idempotent (the residual mean is zero). It must still be applied with the **training** mean on any test block.

---

## 5. KPCA protocol

KPCA builds a kernel on **observations**:

$$K_{ii'} = k(\mathbf{x}_i, \mathbf{x}_{i'}), \qquad K \in \mathbb{R}^{m \times m}.$$

### 5.1 Paper-lineage solver (Python)

```python
KernelPCA(
    kernel="rbf" | "poly",
    n_components=Kmax or None,
    eigen_solver="arpack",
    remove_zero_eig=True,
    fit_inverse_transform=False,
)
```

Do **not** use `kernel="precomputed"` or `eigen_solver="dense"` when the goal is replication of the original R / kernlab protocol.

The public R implementation uses `kernlab::kpca` with a dense eigendecomposition of the centered kernel, then truncates to \(K_{\max}\) under `bounded_by_features`. That is the R analogue of the bounded-spectrum policy, not a second scientific method.

### 5.2 Kernel centering

For `sklearn.KernelPCA(kernel="rbf"|"poly")` and for `kernlab::kpca`, centering is applied to the kernel in feature space. Do not add a second mean-centering of \(\mathbf{X}\) in raw mode.

### 5.3 Spectrum policy

```yaml
kpca:
  spectrum_policy:
    mode: full_spectrum | bounded_by_features
```

- **full_spectrum**: retain the positive eigenspectrum returned by the solver; used to inspect Gaussian KPCA without an artificial cap.
- **bounded_by_features**: paper-lineage / anti-explosion cap

$$K_{\max} = \min(m-1,\, p).$$

### 5.4 Zero eigenvalues

```yaml
kpca:
  remove_zero_eig: true
```

---

## 6. KTPCA protocol

KTPCA builds a kernel on **variables** (data vectors):

$$K_{j\ell} = k(\mathbf{X}_{:j},\, \mathbf{X}_{:\ell}), \qquad K \in \mathbb{R}^{p \times p}.$$

```yaml
ktpca:
  mean_center_columns: true
  kernel_center: false
```

Do **not** double-center the KTPCA Gram matrix (\(HKH\)). Column centering of \(\mathbf{X}\) is the centering that belongs to KTPCA.

**Factor scores** (train, and the same \(\mathbf{V}_d\) on a test block):

$$\mathbf{Z} = \mathbf{X}_c \mathbf{V}_d,$$

where the columns of \(\mathbf{V}_d\) are the leading eigenvectors of the (optionally kernelized) variable-space operator, truncated to the CEV dimension \(d\).

KTPCA therefore never forms an \(m \times m\) kernel. Its leading cost is a \(p \times p\) eigenproblem.

---

## 7. Gaussian \(\rho^2\) estimation

\(\rho^2\) is a **data-dependent scale**, estimated independently for each method on the training prefix. It is never reused across methods.

### 7.1 KPCA \(\rho^2\) (observation space)

$$\rho^2_{\mathrm{KPCA}} = \frac{1}{m}\sum_{i=1}^{m} \min_{i' \neq i} \|\mathbf{x}_i - \mathbf{x}_{i'}\|^2.$$

### 7.2 KTPCA \(\rho^2\) (variable space)

Compute the estimate on the **column-centered transpose**:

$$\rho^2_{\mathrm{KTPCA}} = \frac{1}{p}\sum_{j=1}^{p} \min_{\ell \neq j} \|\mathbf{X}_{c,:j} - \mathbf{X}_{c,:\ell}\|^2.$$

**Reference implementation:**

```python
def rho2_expected_kpca(X):
    return rho2_expected_rows(X)

def rho2_expected_ktpca(X):
    Xc = X - X.mean(axis=0, keepdims=True)
    return rho2_expected_rows(Xc.T)
```

Using `X.T` without column centering is incorrect whenever column means are not already zero (raw data). With z-scoring the numerical effect is negligible; the centered formula is still the definition.

---

## 8. \(\rho^2\) estimator policy

```yaml
rho2:
  estimator: nearest_neighbor | median_pairwise
  epsilon_floor: 1.0e-6
```

### 8.1 `nearest_neighbor` (paper-lineage default)

$$\rho^2 = \frac{1}{m}\sum_i \min_{i' \neq i} \|\mathbf{x}_i - \mathbf{x}_{i'}\|^2.$$

For KTPCA replace \(m\) by \(p\) and \(\mathbf{x}_i\) by the centered columns (Section 7.2).

### 8.2 `median_pairwise` (robust estimator)

$$\rho^2 = \operatorname{median}_{i < i'} \|\mathbf{x}_i - \mathbf{x}_{i'}\|^2.$$

### 8.3 Effective scale

To avoid \(\rho^2 \to 0 \Rightarrow \gamma \to \infty\):

$$\rho^2_{\mathrm{expected}} = \max(\rho^2,\, \varepsilon), \qquad
\gamma = \frac{1}{2\rho^2_{\mathrm{expected}}}.$$

The Gaussian kernel is \(k(\mathbf{u},\mathbf{v}) = \exp(-\gamma \|\mathbf{u}-\mathbf{v}\|^2)\).  
`kernlab::rbfdot(sigma=γ)` uses the same coefficient.

---

## 9. Large-scale \(\rho^2\)

```yaml
rho2:
  large_scale:
    threshold_samples: 10000
```

- **nearest_neighbor**: if \(m > 10{,}000\), replace the full pairwise matrix by a KNN search (`exact` | `knn_search` | `approximate_knn`).
- **median_pairwise**: if \(m > 10{,}000\), estimate from sampled pairs (`pair_sample_size: 100000`).

The R Layer A tree currently computes exact 1-NN \(\rho^2\) via `dist()`. The \(10{,}000\) threshold is the governed Python policy and a documented R limitation (no Nyström switch; see Section 10).

---

## 10. Nyström kernel approximation

Nyström is applied **after** \(\rho^2\) and \(\gamma\) have been fixed.

```
X → estimate ρ² (train-only, method space)
  → ρ²_expected = max(ρ², ε)
  → γ = 1 / (2 ρ²_expected)
  → define the Gaussian kernel
  → Nyström, if enabled and m > threshold
```

```yaml
kernel_approximation:
  method: nystrom
  enable_if_samples_gt: 10000
  random_state: 42
```

**Rule:** Nyström must not be used to estimate \(\rho^2\).

`landmarks` (Nyström feature-map width) and `r_list[-1]` (PCA rank after the map) are **separate** parameters (Section 14.2).

The public R tree records `NYSTROM_THRESHOLD_M_REF = 10000` but does not switch solvers. Python does. For the current ten datasets, \(m_{\mathrm{train}} \le 10{,}000\), so both stacks remain exact.

---

## 11. Standard DR configuration

The block below is the shared scientific configuration. R stores the same rules in `config_dr.R` (polynomial / Gaussian tables, CEV list, \(\rho^2\) estimator). Python stores them under `dr:` in YAML.

```yaml
dr:
  methods: ["KPCA", "KTPCA", "raw"]
  kpca:
    spectrum_policy: "bounded_by_features"  # or "full_spectrum"
    eigen_solver: "arpack"                  # Python paper-lineage; R uses dense then truncates
  rho2:
    epsilon_floor: 1.0e-6
    estimator: "nearest_neighbor"           # or "median_pairwise"
    large_scale:
      threshold_samples: 10000
      median_pairwise:
        pair_sample_size: 100000
  kernels:
    family: ["PL1", "PL2", "PL3", "GA1", "GA2", "GA3"]
    # Group A and Group B currently share PL2/PL3: gamma=0.5, coef0=0.5.
    # Separate keys are retained for governance; do not collapse them.
    poly_rules:
      group_A:
        PL1: {kernel: "poly", degree: 1, coef0: 0.0, gamma: 1.0, short: "PL1dot"}
        PL2: {kernel: "poly", degree: 2, coef0: 0.5, gamma: 0.5, short: "PL2_x+0.5_sq"}
        PL3: {kernel: "poly", degree: 3, coef0: 0.5, gamma: 0.5, short: "PL3_x+0.5_cu"}
      group_B:
        PL1: {kernel: "poly", degree: 1, coef0: 0.0, gamma: 1.0, short: "PL1dot"}
        PL2: {kernel: "poly", degree: 2, coef0: 0.5, gamma: 0.5, short: "PL2_0.5x+0.5_sq"}
        PL3: {kernel: "poly", degree: 3, coef0: 0.5, gamma: 0.5, short: "PL3_0.5x+0.5_cu"}
    gaussian_rules:
      estimator: "rho2_expected"
      scales:
        GA1: {scale: 1.00, short: "GA1_rho2exp"}
        GA2: {scale: 0.90, short: "GA2_0.90rho2"}
        GA3: {scale: 1.10, short: "GA3_1.10rho2"}
      governance:
        train_only: true
        method_space_specific: true
  nystrom:
    enabled: true
    mode: "FAIR"
    threshold_m: 10000
    landmarks: 1024
    r_list: [512]
    landmark_selection: "uniform"
    seed: 42

protocol:
  cpv_list: [0.75, 0.80, 0.85, 0.90, 0.95]
```

**CEV and CPV.** In this project the two names denote the **same threshold grid** on cumulative explained variance. CEV is the cumulative ratio of stored (positive) eigenvalues; CPV in the Python config is that threshold. A reported \(d\) is the smallest dimension whose CEV is at least the threshold.

Suggested Nyström landmark counts (guidance only; not a search surface):

| Regime | \(p\) | landmarks | last \(r\) |
|--------|------:|----------:|-----------:|
| \(m \approx 19{,}000\), \(p = 27\) | 27 | 512–1024 | 512 |
| \(m \approx 21{,}000\), \(p = 81\) | 81 | 1024–2048 | 512–1024 |
| \(m \approx 50{,}000\), \(p = 200\) | 200 | 2048–4096 | 1024–2048 |

---

## 12. Experimental decision flow

1. Run **full-spectrum** mode (no \(K_{\max}\)) when the scientific question is the unrestricted Gaussian spectrum.
2. Run Gaussian KPCA / KTPCA with both \(\rho^2\) estimators (`nearest_neighbor`, `median_pairwise`) if a robustness check is required. The locked paper-lineage estimator is `nearest_neighbor`.
3. Compare at CEV \(\in \{0.75, 0.80, 0.85, 0.90, 0.95\}\):
   - \(\rho^2_{\mathrm{expected}}\) and \(\gamma\);
   - eigenvalue decay;
   - \(d\) at each threshold;
   - intrinsic DR metrics.
4. If both estimators still produce dimensional explosion (configured, not tuned):
   - set `bounded_by_features`;
   - \(K_{\max} = \min(m-1,\, p)\);
   - report the run explicitly as **bounded-spectrum KPCA**.

The locked R Layer A gold run uses `bounded_by_features`, CEV \(\{0.75, 0.95\}\), and all six kernels.

---

## 13. Required artifacts

Every run must persist:

- preprocessing / scaling mode;
- method (KPCA / KTPCA / PCA);
- kernel name and short label;
- \(\rho^2\) estimator, raw \(\rho^2\), \(\rho^2_{\mathrm{expected}}\), \(\gamma\), and whether \(\varepsilon\) was applied;
- spectrum policy and \(K_{\max}\) (if used);
- eigenvalues and cumulative explained variance;
- \(d\) at each CEV threshold (`cpv_to_d.json`);
- intrinsic DR metrics;
- Nyström settings (or an explicit “not implemented / not applied” record).

---

## 14. Implementation notes (v1.0 addendum — 2026-04-30)

### 14.1 KTPCA `kernel_center = false`

Confirmed: KTPCA does not apply \(HKH\). Column centering of \(\mathbf{X}\) is the correct centering. This matches the original paper protocol.

### 14.2 Nyström `landmarks` versus `r_list[-1]`

| Parameter | Role | Config key |
|-----------|------|------------|
| `landmarks` | number of Nyström landmark points (feature-map width) | `dr.nystrom.landmarks` |
| `r_list[-1]` | PCA rank after the Nyström map | `dr.nystrom.r_list` |

These two integers must not be conflated.

### 14.3 KTPCA \(\rho^2\) uses \(\mathbf{X}_c^\top\)

The Python estimator in `src/dr/estimators/rho_ktpca.py` must match Section 7.2:

```python
Xc = X_train - X_train.mean(axis=0, keepdims=True)
return kernel_estimate_rho2_expected(Xc.T)
```

`X_train.mean(axis=0)` is train-only. The same centering is used in the R function that estimates \(\rho^2\) on the KTPCA variable matrix.

---

*End of protocol v1.0.*
