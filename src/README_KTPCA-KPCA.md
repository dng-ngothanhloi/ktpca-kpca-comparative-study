# KTPCA vs KPCA — Kernel-Based Dimensionality Reduction Experiment Pipeline

Public companion code for the KTPCA versus KPCA study (IEEE Access manuscript, 19 October 2026). This tree computes **intrinsic** dimensionality-reduction metrics on a train-prefix split: variance concentration, geometric fidelity, and local neighbourhood preservation.

The scientific rules are in [`docs/Kernel_Mathematical-Algorithms_v1.0.md`](../docs/Kernel_Mathematical-Algorithms_v1.0.md). This README is only how to configure and run the R code.

---

## 1. What this tree does

| Method | Kernel space | Leading eigenproblem |
|--------|----------------|----------------------|
| PCA | variables, linear | SVD of column-centered $\mathbf{X}$ |
| KPCA | observations (rows) | $m \times m$ centered kernel |
| KTPCA | variables (columns) | $n \times n$ kernel; scores $\boldsymbol{\Omega} = \mathbf{X}_c\mathbf{E}$ |

All three methods share the same datasets, 90 % / 10 % prefix split, train-only scaling, and CER grid. KPCA and KTPCA share the six governed kernels PL1–PL3 and GA1–GA3. There is no hyperparameter search.

**Entry points (use these):**

```
runner/experiment_pca.R
runner/experiment_kpca.R
runner/experiment_ktpca.R
PerformanceBenchmark_HamNhan.R
```

The benchmark calls those three runners. It does not have a separate pipeline.

The R folder may be named `src` (this repository) or copied as `src` into another project. Imports do not depend on the folder name. Dataset paths (`data/NEW_WAY/...`) are relative to the **project root**, not to this folder.

---

## 2. Layout

```
<project-root>/
├── data/NEW_WAY/                 # input workbooks
├── artifacts/r_paperA/           # run output
└── src/   or   src/            # this tree
    ├── config_dr.R               # datasets, kernels, CER, ρ², scaling
    ├── load_r_modules.R          # loader (name-agnostic)
    ├── PerformanceBenchmark_HamNhan.R
    ├── data/
    ├── preprocessing/
    ├── dr/                       # pca, kpca, ktpca, kernels, spectrum
    ├── metric/
    └── runner/
        ├── experiment_pca.R
        ├── experiment_kpca.R
        ├── experiment_ktpca.R
        └── common.R
```

Copy the **whole** tree. A single experiment file cannot run alone.

---

## 3. Requirements

R ≥ 4.2 and:

```r
install.packages(c("kernlab", "readxl", "openxlsx", "jsonlite"))
```

From the project root:

```bash
Rscript -e 'cat(R.version.string, "\n")'
Rscript -e 'pkgs <- c("kernlab", "readxl", "openxlsx", "jsonlite");
  for (p in pkgs) cat(sprintf("%-10s %s\n", p,
    if (requireNamespace(p, quietly=TRUE)) as.character(packageVersion(p)) else "MISSING"))'
```

---

## 4. Configuration

Edit **`config_dr.R`** at the root of this tree. That file is the single source of datasets, kernel rules, CER thresholds, the $$\rho^2$$ estimator, and scaling.

### 4.1 Datasets

Each record is relative to the project root:

```r
DATASETS <- list(
  list(id = "SET2_CPI", path = "data/NEW_WAY/CPI.xlsx",
       group = "A", target_col = "CPI", scaling = "mean_center"),
  list(id = "SET6_DJI", path = "data/NEW_WAY/DJI.xlsx",
       group = "B", target_col = "Close", scaling = "mean_center")
)
```

| Field | Role |
|-------|------|
| `id` | output folder name |
| `path` | path from the project root |
| `group` | `"A"` or `"B"` (polynomial table; PL2/PL3 currently match) |
| `target_col` | dropped from the feature matrix |
| `scaling` | `"none"` \| `"mean_center"` \| `"standard"` — fitted on train only |

The locked Tier 1 inventory uses `scaling = "mean_center"` on all ten NEW_WAY sets. Comment out any dataset you do not need; do not add a search loop.

### 4.2 Pipeline constants

| Object | Locked default | Meaning |
|--------|----------------|---------|
| `TRAIN_RATIO` | `0.90` | prefix split; no shuffle |
| `CER_LIST` | `c(0.75, 0.95)` | Cumulative eigenvalue ratio (CER) thresholds. Under PL1, KPCA and KTPCA recover the PCA spectrum, so CER coincides with the cumulative explained-variance ratio of PCA. |
| `SPECTRUM_POLICY` | `"bounded_by_features"` | $K_{\max}=\min(m-1,n)$ for KPCA |
| `RHO2_ESTIMATOR` | `"nearest_neighbor"` | 1-NN squared distance |
| `EPSILON_FLOOR` | `1e-6` | $\rho^2_{\mathrm{expected}}=\max(\rho^2,\varepsilon)$ |
| `LARGE_SCALE_THRESH` | `4000` | pairwise DR metrics switch to a subsample |
| `SUBSAMPLE_SIZE` | `2000` | subsample length |
| `SUBSAMPLE_SEEDS` | `c(42, 52, 62)` | three repeats, then average |
| `KERNEL_IDS` | `c("PL1","PL2","PL3","GA1","GA2","GA3")` | subset in `config_dr.R` if needed |

### 4.3 Kernels (fixed; not a search surface)

Polynomial, both groups:

| Kernel | Form |
|--------|------|
| PL1 | $\langle x,y\rangle$ (`degree=1`, `gamma=1`, `coef0=0`) |
| PL2 | $(0.5\langle x,y\rangle+0.5)^2$ |
| PL3 | $(0.5\langle x,y\rangle+0.5)^3$ |

Gaussian, $\sigma = 1/(2 \cdot s \cdot \rho^2_{\mathrm{expected}})$:

| Kernel | $s$ |
|--------|------:|
| GA1 | 1.00 |
| GA2 | 0.90 |
| GA3 | 1.10 |

$\rho^2$ is the mean nearest-neighbour squared Euclidean distance, **train-only**, in the method’s kernel space (rows for KPCA, centered columns for KTPCA).

### 4.4 Environment overlays

| Variable | Effect |
|----------|--------|
| `RUN_DIR=...` | write into this folder instead of a new timestamp |
| `RUN_INTRINSIC_METRICS=FALSE` | skip pairwise intrinsic metrics (timing only) |

In R, the same names may be assigned in the global environment before the runner starts.

---

## 5. How to run

Always from the **project root** (the directory that contains `data/`).

### This repository (`src`)

```bash
cd /path/to/ktpca-kpca-comparative-study

# One method
Rscript src/runner/experiment_pca.R
Rscript src/runner/experiment_kpca.R
Rscript src/runner/experiment_ktpca.R


# Reuse a folder
RUN_DIR=artifacts/r_paperA/my_run Rscript src/runner/experiment_kpca.R
```

RStudio: set the working directory to the project root, then

```r
source("src/runner/experiment_kpca.R")
```

If the file is sourced (not `Rscript`’d), it loads the modules and defines `run_kpca_experiment()`. Call that function yourself, or use `Rscript` for an automatic run.

### Standalone copy named `src`

```text
other-project/
├── data/NEW_WAY/          # same workbooks, same relative paths
├── artifacts/
└── src/                   # copy of this entire tree
```

```bash
cd /path/to/other-project
Rscript src/runner/experiment_pca.R
Rscript src/runner/experiment_kpca.R
Rscript src/runner/experiment_ktpca.R
```

If a script cannot see `config_dr.R`, the working directory is not the project root, or the copy is incomplete.

To run a subset of kernels, edit `KERNEL_IDS` in `config_dr.R`.

### Performance benchmark

`src/PerformanceBenchmark_HamNhan.R` times PCA, KPCA, and KTPCA on synthetic $N(0,1)$ matrices and checks the PL1 identity. Sourcing it only defines the functions. Call them from the project root. Set `BENCH_DATA_SOURCE <- "random"` before creating the matrices. That is the default when the variable is unset.

The six random matrices are $5000 \times 100$, $7000 \times 100$, $9000 \times 100$, $500 \times 5000$, $500 \times 7000$, and $500 \times 9000$. KPCA’s eigenproblem grows with $m^3$ and KTPCA’s with $n^3$, so the $m = 9000$ and $n = 9000$ cases are the expensive ones. Each timing call fixes CER at 0.95, keeps kernels PL1 and GA1, and skips intrinsic metrics. `RUN_DIR` does not redirect these runs.

```r
source("src/PerformanceBenchmark_HamNhan.R")
BENCH_DATA_SOURCE <- "random"

# Small PL1 check on one N(0,1) matrix, 200 x 20.
# pl1_match is TRUE when PCA, KPCA-PL1 / sqrt(m_train), and KTPCA-PL1 agree.
compare_pca_kpca_ktpca(200, n_features = 20)

cases <- create_benchmark_matrices()
benchmark_pca(cases)
benchmark_kpca(cases)
benchmark_ktpca(cases)
```

From the shell, the small check is:

```bash

Rscript -e 'source("src/PerformanceBenchmark_HamNhan.R"); BENCH_DATA_SOURCE <- "random"; cases <- create_benchmark_matrices(); benchmark_pca(cases);'
Rscript -e 'source("src/PerformanceBenchmark_HamNhan.R"); BENCH_DATA_SOURCE <- "random"; cases <- create_benchmark_matrices(); benchmark_ktpca(cases);'
Rscript -e 'source("src/PerformanceBenchmark_HamNhan.R"); BENCH_DATA_SOURCE <- "random"; cases <- create_benchmark_matrices(); benchmark_kpca(cases);'
```

`create_benchmark_matrices()` writes the six RDS files under `artifacts/benchmark_hamnhan/matrices_random/`. Pass `create_benchmark_matrices(force = TRUE)` to rebuild them. A dummy `Date` column and a constant `critical_temp` column are stored with each matrix and then dropped by the loader; the features are the $N(0,1)$ block.

```
artifacts/benchmark_hamnhan/
├── matrices_random/                       # random RDS and manifest.csv
├── runs/{dataset_id}/{pca,kpca,ktpca}/   # one experiment folder per case
├── benchmark_stages_{pca,kpca,ktpca}.csv
└── compare_pl1_pca_kpca_ktpca.csv
```

`benchmark_stages_*.csv` is the only place stage cost is recorded. The clocks match the previous run. PCA times column centering and the SVD, while $\mathbf{X}_c$ and the SVD object are still referenced for the heap high-water; the score products $\mathbf{Z} = \mathbf{X}_c\mathbf{V}$ are outside that clock. KPCA times the centered $m \times m$ kernel and its eigenproblem. KTPCA times the $n \times n$ kernel and its eigenproblem. In both kernel methods the score projection is outside the clock. The experiment runners do not write `complexity_stages_*.csv`. `compare_pl1_pca_kpca_ktpca.csv` reports the score gap and the eigenvalue gap.

---

## 6. Output

```
artifacts/r_paperA/{timestamp}/
├── rho2_metadata_kpca.json          # KPCA / KTPCA only
├── intrinsic_DR_summary_{pca,kpca,ktpca}.csv
└── {dataset_id}/
    └── {PCA|KPCA|KTPCA}/
        └── {PCA|kernel_short}/
            ├── eigenvalues.csv
            ├── variance.xlsx
            ├── kernel_meta.json
            ├── cer_to_d.json
            └── cer_0.75/
                ├── projected_data.csv
                └── intrinsic_metrics.json
```

Summary columns include `n_components_keep`, geometry metrics, `d_over_n`, and large-scale subsample disclosure (`subsample_size_used`, `subsample_repeats`, `subsample_seeds`). `n_samples_used` is the **scope** size (train prefix), never the subsample length. SVD and kernel-eigen wall time and peak memory are collected only by `PerformanceBenchmark_HamNhan.R`.


---

## 7. Nyström

R does **not** switch KPCA to Nyström. `kernlab::kpca` always factorises the full $m \times m$ kernel. Python switches at `m_train > 10000`. The ten locked datasets stay below that threshold, so both languages remain exact. The gap is documented, not silently approximated.

---

## 8. Troubleshooting

| Symptom | Cause | Action |
|---------|--------|--------|
| `Cannot locate the R source tree` | incomplete copy or wrong working directory | copy the whole tree; `cd` to the project root |
| `File not found` / `[SKIP]` | workbook path | check `path` in `config_dr.R` against `data/NEW_WAY/` |
| `features > m-1` | $K_{\max}$ | already capped as $\min(m-1,p)$ |
| `NaN` in a metric | $d=1$ or a degenerate block | recorded and the run continues |
| `cannot allocate vector` | full `dist()` on a large $m$ | raise RAM or lower `LARGE_SCALE_THRESH` |

---

## 9. Citation and licence

MIT licence: `LICENSE` (repository root and this tree).  
If you use this code, cite `CITATION.cff`.

---

## 10. File map

| Path | Role |
|------|------|
| `config_dr.R` | configuration |
| `load_r_modules.R` | path-agnostic loader |
| `runner/experiment_pca.R` | PCA experiment |
| `runner/experiment_kpca.R` | KPCA experiment |
| `runner/experiment_ktpca.R` | KTPCA experiment |
| `runner/common.R` | shared experiment helpers |
| `dr/*.R` | solvers |
| `metric/intrinsic.R` | intrinsic metrics |
| `PerformanceBenchmark_HamNhan.R` | runtime benchmark and PL1 check |
