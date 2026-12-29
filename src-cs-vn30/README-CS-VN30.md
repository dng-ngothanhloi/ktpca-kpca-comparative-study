# KTPCA–LSTM forecasting case study: VN30

This note documents the VN30 application of Kernel-Based PCA (KTPCA) followed by a Long Short-Term Memory (LSTM) forecasting model. The exposition follows the notation and experimental design of the accompanying IEEE Access manuscript.

---

## 1. Overview of KTPCA

Let the predictor matrix be

$$
\mathbf{X} = [\mathbf{X}_1,\ldots,\mathbf{X}_n] \in \mathbb{R}^{m \times n},
$$

where $m$ is the number of observations and $n$ is the number of explanatory variables. In Kernel Principal Component Analysis (KPCA) a kernel is evaluated between **observations** (rows), so the Gram matrix is $m \times m$. In KTPCA a kernel is evaluated between **data vectors** (columns):

$$
\kappa : \mathbb{R}^{m} \times \mathbb{R}^{m} \to \mathbb{R}.
$$

After mean-centring of $\mathbf{X}$, KTPCA constructs the $n \times n$ kernel matrix

$$
\mathbf{K} = \bigl[\kappa(\mathbf{X}_i,\mathbf{X}_j)\bigr]_{1\le i,j\le n}
$$

and solves the eigenproblem $\mathbf{K}\mathbf{v}_j = \lambda_j \mathbf{v}_j$, with $\lambda_1 \ge \lambda_2 \ge \cdots \ge \lambda_n \ge 0$. The loading matrix of the first $d$ eigenvectors is $\mathbf{E} \in \mathbb{R}^{n \times d}$. The reduced representation is the linear projection

$$
\boldsymbol{\Omega} = \mathbf{X}\mathbf{E} \in \mathbb{R}^{m \times d}, \qquad d \ll n.
$$

Thus KTPCA uses a kernel to determine nonlinear projection directions, but the reduced coordinates remain a linear map of the original predictors. When $\kappa$ is the inner product, $\mathbf{K}$ coincides with the covariance operator and KTPCA reduces to PCA.

The retained dimension $d$ is the smallest integer such that the cumulative eigenvalue ratio reaches a prescribed threshold,

$$
\mathrm{CER}(d) = \frac{\sum_{i=1}^{d} \lambda_i}{\sum_{i=1}^{n} \lambda_i} \times 100.
$$

The VN30 LSTM case study fixes the CER threshold at **75%**. For a nonlinear kernel, CER measures concentration of the kernel spectrum; it is a screening rule for $d$, not a guarantee of forecast accuracy.

Two kernel families are used, with parameters held fixed across datasets as in the manuscript:

| Identifier | Kernel | Parameters |
|---|---|---|
| PL1 | $\kappa(\boldsymbol{\chi}_i,\boldsymbol{\chi}_j)=\langle \boldsymbol{\chi}_i,\boldsymbol{\chi}_j\rangle$ | inner product |
| PL2 | $(c_1\langle \boldsymbol{\chi}_i,\boldsymbol{\chi}_j\rangle + c_2)^{d}$ | $c_1=0.5$, $d=2$, $c_2=0.5$ |
| PL3 | same polynomial family | $c_1=0.5$, $d=3$, $c_2=0.5$ |
| GA1 | $\exp\bigl(-\|\boldsymbol{\chi}_i-\boldsymbol{\chi}_j\|^2/(2\rho^2)\bigr)$ | $\rho^2=\rho^2_{\mathrm{ktpca}}$ |
| GA2 | same Gaussian family | $\rho^2=0.90\,\rho^2_{\mathrm{ktpca}}$ |
| GA3 | same Gaussian family | $\rho^2=1.10\,\rho^2_{\mathrm{ktpca}}$ |

For KTPCA the expected Gaussian scale is the average minimum squared distance between data vectors,

$$
\rho^2_{\mathrm{ktpca}} = \frac{1}{n}\sum_{j=1}^{n}\min_{i\neq j}\|\mathbf{X}_i-\mathbf{X}_j\|^2.
$$

Out-of-sample accuracy of a forecasting model is summarised by

$$
\mathrm{RMSE}_{\mathrm{out}} = \sqrt{\frac{1}{p}\sum_{i=1}^{p}\bigl(Y_{T+i}-\widehat{Y}_{T+i}\bigr)^2}.
$$

Pairwise equality of forecast-error sequences is assessed by the Diebold–Mariano (DM) test.

---

## 2. Experiment pipeline for the VN30 case study

### 2.1 Data and prediction target

The VN30 workbook contains $m=366$ daily observations. The response is the VN30 Index; the remaining $n=34$ columns are the original predictors. For the LSTM model the index is converted to the daily return

$$
Y_t = \frac{P_t-P_{t-1}}{P_{t-1}}.
$$

The first row of $\mathbf{X}$ is dropped so that predictors and returns are aligned, leaving 365 paired observations. The sample is split in chronological order in the ratio $8:1:1$:

| Block | Observations |
|---|---:|
| Training | 292 |
| Validation | 36 |
| Test | 37 |

The response $Y_t$ is never included in $\mathbf{X}$. Latent factors are computed from the predictors only.

### 2.2 Dimension reduction

KTPCA is fitted on the mean-centred **training** predictors. The kernel matrix is $n\times n=34\times 34$. Eigenvectors associated with the leading eigenvalues are retained until $\mathrm{CER}(d)\ge 75\%$. The loading matrix $\mathbf{E}$ estimated on the training block is held fixed thereafter.

On the validation path, predictor means are recomputed from the expanding window of observations available at each validation origin, while $\mathbf{E}$ remains the training loading matrix. On the test path, predictors are mean-centred with the mean of the combined training and validation blocks and then projected with the same $\mathbf{E}$. The kernel is not re-estimated on validation or test observations.

### 2.3 LSTM map

Let $\boldsymbol{\omega}_t\in\mathbb{R}^{d}$ denote row $t$ of $\boldsymbol{\Omega}$. The implemented LSTM input at time $t$ is the sequence of contemporaneous and lagged factor vectors

$$
\bigl(\boldsymbol{\omega}_{t-L},\ldots,\boldsymbol{\omega}_{t}\bigr) \longmapsto Y_t,
$$

with lag length $L\in\{5,10\}$, hence sequences of length $6$ and $11$. This is a same-day (nowcast) map: the predictor vector $\mathbf{X}_t$ is treated as known when $Y_t$ is scored. The realised return $Y_t$ enters the expanding window only **after** $\widehat{Y}_t$ has been produced.

The network comprises one LSTM layer with $d$ hidden units, a dense layer of two ReLU units, and a linear output unit. Training uses Adam and mean squared error, a maximum of 100 epochs, and early stopping with patience 10. Hyper-parameters $(L,\text{batch size},\text{learning rate})$ are chosen by minimising expanding-window validation RMSE on the grid

$$
L\in\{5,10\},\quad
\text{batch size}\in\{16,32\},\quad
\text{learning rate}\in\{10^{-3},5\times 10^{-4}\}.
$$

The hidden width equals $d$, so the LSTM capacity changes with the kernel through the CER rule.

### 2.4 Software architecture

The driver is `vn30_experiment_forecasting.R`. Configuration constants live in `config_cs.R`. Step scripts keep the original file names.

```
VN30 workbook
    │
    ▼
[01] KTPCA on mean-centred training predictors
    │     kernel K, spectrum, CER → d, loadings E, factors Ω
    ▼
[04] LSTM hyper-parameter search on the validation block
    │     sources [02] LSTM utilities and [03] expanding-window validation
    │     writes the validation-RMSE minimiser for the current kernel
    ▼
[05] Expanding-window test forecasts with the selected LSTM settings
    │     writes the 37-point test forecast and test RMSE / MAE
    ▼
[06] Assembly of the six kernel forecast vectors
          pairwise DM tests (h = 1, squared-error loss) and Holm correction
```

Steps 02 and 03 are libraries. They are sourced by 04 (and 02 by 05); they are not independent command-line stages.

Step 04 selects LSTM hyper-parameters **within one kernel**. Step 06 reports all $\binom{6}{2}=15$ pairwise DM comparisons. It does **not** implement the manuscript’s sequential kernel tournament (retain a champion model, challenge it with the next kernel, update on a DM or RMSE rule). Ranking kernels by test RMSE is left to the analyst; a lower RMSE is not, by itself, a Holm-significant DM rejection.

### 2.5 Artefacts

Each run writes

```
artifacts/cs_vn30/{run_id}/
  run_config.json
  PL1/ PL2/ PL3/ GA1/ GA2/ GA3/
    ktpca_objects.rds
    eigenvalues.csv
    ktpca_reduced.xlsx
    grid_search_results.csv
    best_lstm_params.rds
    validation_forecasts.csv
    run_summary.csv
    test_forecasts.csv
    grid_search_checkpoint.rds
    test_forecast_checkpoint.rds
  lstm/
    PL1/ PL2/ PL3/ GA1/ GA2/ GA3/
      lstm_test_01.keras ... lstm_test_37.keras
      model_manifest.csv
  compare/
    forecast_panel.csv
    forecast_panel.xlsx
    dm_holm.csv
    kernel_summary.csv
```

`run_id` is a timestamp when step 01 (or the full pipeline) starts a new experiment. Steps 04, 05 and 06 reuse the latest existing timestamped run unless `--run-id` is supplied.

---

## 3. Guideline for executing the experiment

### 3.1 Software requirements

The VN30 KTPCA–LSTM case study of the manuscript was executed by **Thanh Do Van** on Windows. Reproduction of that experiment requires the same operating system and the same library versions:

| Component | Required version |
|---|---|
| Operating system | Windows 11 x64 |
| R | 4.5.1 (`ucrt`, `x86_64-w64-mingw32`) |
| `readxl` | 1.6.0 |
| `openxlsx` | 4.2.8.1 |
| `kernlab` | 0.9.33 |
| `keras3` | 1.5.1 |
| `tensorflow` (R) | 2.20.0 |
| `reticulate` | 1.47.0 |
| Python | 3.12.6 |
| TensorFlow | 2.21.0 |
| Keras | 3.15.1 |
| NumPy | 2.5.4 |

Readable pins: `src-cs-vn30/env/r-packages.txt` and `src-cs-vn30/env/requirements.txt`. `config_cs.R` sources `src-cs-vn30/env/activate.R`. When `renv/library` or `.venv` is present, the pipeline uses that locked baseline stack. When those directories are absent, the host libraries already installed on the machine are used.

On the Windows machine of Thanh Do Van, run the pipeline with the existing libraries if they already match the table above. Isolated `renv` / `.venv` setup is optional on that machine.

```bat
Rscript src-cs-vn30\env\check_env.R
```

If Windows is not available, create the locked library stack on the current machine and run the experiment there:

```bash
bash src-cs-vn30/env/setup_env.sh
Rscript src-cs-vn30/env/check_env.R
```

macOS / Linux manual equivalent:

```bash
Rscript -e 'if (!requireNamespace("renv", quietly=TRUE)) install.packages("renv", repos="https://cloud.r-project.org")'
Rscript -e 'renv::restore(project="src-cs-vn30", prompt=FALSE)'
uv python install 3.12.6
"$(uv python find 3.12.6)" -m venv src-cs-vn30/.venv
src-cs-vn30/.venv/bin/python -m pip install --upgrade pip
src-cs-vn30/.venv/bin/python -m pip install -r src-cs-vn30/env/requirements.txt
Rscript src-cs-vn30/env/check_env.R
```

Every item reported by `check_env.R` should be `OK` before steps 04 or 05.

**Warning.** A locked library stack on macOS or Linux does not recreate the Windows numerical environment. Retraining the LSTM from the archived grid-search hyper-parameters does **not** guarantee that the published test forecasts, RMSE, MAE or Diebold–Mariano statistics will be recovered.

### 3.2 Configuration

Edit the constants block in `config_cs.R` before a run.

| Constant | Role in the VN30 LSTM study |
|---|---|
| `DATA_FILE` | Workbook name; default `VN30.xlsx` |
| `TARGET_COL` | Response column; default `VN30` |
| `DATA_PATH` | Optional absolute path; empty triggers a search for `DATA_FILE` |
| `ARTIFACTS_DIR` | Root of run folders; default `artifacts/cs_vn30` |
| `KERNEL_LIST` | Kernels executed when `--kernels all` |
| `SIGMA_LOCK` | `TRUE`: frozen Gaussian bandwidths; `FALSE`: recompute $\rho^2_{\mathrm{ktpca}}$ |
| `VAR_THRESHOLD` | CER threshold as a proportion; default `0.75` |
| `SPLIT_TRAIN`, `SPLIT_VAL` | Chronological split; default $0.80$, $0.10$ |
| LSTM grid, `MAX_EPOCHS`, `PATIENCE` | Validation search and early stopping |

When `SIGMA_LOCK=FALSE`, $\rho^2_{\mathrm{ktpca}}$ is estimated from the leading 90% of the **original** predictor rows (before the return alignment drop), after column mean-centring. The Gaussian bandwidth passed to the kernel is $1/(2\rho^2)$ for GA1, and the 0.90 / 1.10 adjustments for GA2 / GA3, rounded to seven decimal places. Polynomial kernels ignore the Gaussian lock.

`SIGMA_LOCK=TRUE` reuses archived VN30 Gaussian bandwidths. That lock is not appropriate for another workbook; set `SIGMA_LOCK=FALSE` and set `TARGET_COL` to the response name of the new file.

### 3.3 Commands

Run from the repository root. Step 06 reads only `{run_id}/{kernel}/test_forecasts.csv` written by step 05 of the same run. Archived `KETQUADUBAO_*.csv` files are not used as DM input.

#### Full pipeline on the declared Windows environment

```bash
Rscript src-cs-vn30/vn30_experiment_forecasting.R \
  --kernels all --steps 01,04,05,06 --sigma-lock TRUE
```

The same sequence may be executed one step at a time. Step 01 creates a new `run_id`. Steps 04, 05 and 06 attach to the latest run unless `--run-id` is given.

```bash
Rscript src-cs-vn30/vn30_experiment_forecasting.R --kernels all --steps 01 --sigma-lock TRUE
Rscript src-cs-vn30/vn30_experiment_forecasting.R --kernels all --steps 04
Rscript src-cs-vn30/vn30_experiment_forecasting.R --kernels all --steps 05
Rscript src-cs-vn30/vn30_experiment_forecasting.R --kernels all --steps 06
```

Step 05 writes one LSTM per test day to `artifacts/cs_vn30/lstm/{kernel}/lstm_test_XX.keras`. The default is `--lstm-models override`: step 05 trains and saves the models. Reuse is off unless it is turned on from the CLI:

```bash
Rscript src-cs-vn30/vn30_experiment_forecasting.R \
  --kernels all --steps 05 --lstm-models reload
```

`--lstm-models reload` forecasts from the saved models and does not retrain.

#### Locked environment when Windows is not available

Create the locked libraries as in Section 3.1, then run the full pipeline:

```bash
Rscript src-cs-vn30/vn30_experiment_forecasting.R \
  --kernels all --steps 01,04,05,06 --sigma-lock TRUE
```

**Warning.** Retraining the LSTM on macOS or Linux does not guarantee recovery of the published forecast series or DM results. After a training run has saved the models, `--lstm-models reload` can recompute those forecasts without retraining.

Help:

```bash
Rscript src-cs-vn30/vn30_experiment_forecasting.R --help
```

Steps 04 and 05 dominate wall-clock time. Checkpoints allow an interrupted grid search or test loop to resume when the configuration signature is unchanged.

### 3.4 What to inspect after a run

1. `run_config.json` — data path, CER threshold, split, `SIGMA_LOCK`, kernel list.
2. `{kernel}/eigenvalues.csv` and `{kernel}/run_summary.csv` — retained $d$, selected LSTM hyper-parameters, validation RMSE, and, after step 05, test RMSE and MAE.
3. `{kernel}/test_forecasts.csv` — observed returns, forecasts and errors on the 37 test days.
4. `lstm/{kernel}/lstm_test_XX.keras` — latest saved test LSTM for that kernel and day.
5. `compare/kernel_summary.csv` — test RMSE and MAE of the six kernels.
6. `compare/dm_holm.csv` — DM statistic, raw $p$-value, Holm-adjusted $p$-value.

A kernel with the smallest test RMSE is not declared optimal by the code. Under the present VN30 test length, Holm-adjusted DM $p$-values may all equal 1 even when raw RMSE values differ.

### 3.5 Scope

This directory implements the **KTPCA + LSTM** VN30 case study only. It does not recompute the manuscript’s KPCA–KTPCA comparison tables, geometric-structure metrics, or CIFAR-10 reconstruction. Those experiments belong to the separate dimensionality-reduction study.
