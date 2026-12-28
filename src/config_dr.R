# Author: Loi Ngo Thanh
# =============================================================================
# config_dr.R — Shared Configuration for KPCA & KTPCA Pipelines
# Version: 2.0 | REQ-01
#
# Task:
#   Single source of datasets, kernel rules, CER thresholds, rho^2 estimator,
#   scaling, split ratio, and intrinsic-metric settings for the src/ tree.
#
# Reads:  none. Dataset paths are declared here; files are opened later by
#         data/load.R and preprocessing/split_scale.R.
# Writes: none.
# =============================================================================

# PerformanceBenchmark_HamNhan.R sets DR_CONFIG_LOCKED before sourcing a
# pipeline so this file does not overwrite the benchmark's DATASETS,
# CER_LIST, or OUTPUT_BASE_DIR. A normal run leaves the flag unset.
if (!(exists("DR_CONFIG_LOCKED", envir = .GlobalEnv, inherits = FALSE) &&
      isTRUE(get("DR_CONFIG_LOCKED", envir = .GlobalEnv)))) {

# ── Output ─────────────────────────────────────────────────────────────────────
OUTPUT_BASE_DIR <- "artifacts/r_paperA"

# ── Pipeline parameters ────────────────────────────────────────────────────────
TRAIN_RATIO        <- 0.90
CER_LIST           <- c(0.75, 0.95)
KERNEL_IDS         <- c("PL1", "PL2", "PL3", "GA1", "GA2", "GA3")
INTRINSIC_SCOPE    <- "train_prefix"
# KPCA spectrum. eigen() is always the full dense m x m spectrum.
# "bounded_by_features": keep K_max = min(m-1, n)
# "full_spectrum": keep every eigenvalue returned by that decomposition
SPECTRUM_POLICY    <- "bounded_by_features"
EIGEN_SOLVER       <- "dense"
RHO2_ESTIMATOR     <- "nearest_neighbor"
D_OVER_P_LIMIT     <- 2
LARGE_SCALE_THRESH <- 4000
SUBSAMPLE_SIZE     <- 2000
# [ISSUE_LOG#219] Multi-seed subsample averaging for DR-metric large-scale
# policy — aligned with Python's SUBSAMPLE_EVAL_REPEATS=3 / seeds=[42,52,62]
# (src/metrics/metrics.py). Applies to mds_stress, rv_coefficient,
# spearman_dist_corr, pearson_dist_corr when large_scale_policy_applied=TRUE.
# Single-seed averaging (repeats=1) would understate estimator variance
# relative to Python's 3-seed average.
SUBSAMPLE_SEEDS    <- c(42, 52, 62)
SUBSAMPLE_REPEATS  <- 3
SUBSAMPLE_SEED     <- SUBSAMPLE_SEEDS[1]  # kept for backward compat (single-seed callers)
EPSILON_FLOOR      <- 1e-6
TRUST_K            <- 5

# [ISSUE_LOG#219] Kernel-level Nyström approximation — NOT implemented in R.
# Python switches KPCA from exact eigendecomposition to Nyström+PCA when
# m_train > dr.nystrom.threshold_m (governed value 10000; see
# src/config/config.base.yaml `dr.nystrom` and src/dr/dr.py::_fit_kpca).
# R's kernlab::kpca() call in run_kpca_pipeline.R always computes the full
# exact m x m kernel matrix regardless of m_train. For the current 10
# governed datasets (m_train <= ~8550 after 90% train-prefix split), this is
# below Python's threshold of 10000, so both pipelines remain in "exact" mode
# and no numerical divergence occurs. This constant documents the threshold
# for reference/comparison only — R does not act on it. See R-004 in
# README_R.md for the full governance note.
NYSTROM_THRESHOLD_M_REF <- 10000  # reference only; R has no Nystrom switch

# ── Datasets ───────────────────────────────────────────────────────────────────
# Each entry: id, path (relative to project root), group, target_col, scaling
# Scaling decision from EDA (Docs/10Set-EDA-Result.md):
#   Group 1 (pre-normalized): scaling="none"
#   Group 2/3 (raw/mixed): scaling="standard"
DATASETS <- list(
  list(id = "SET1_VN30",  path = "data/NEW_WAY/VN30.xlsx",    group = "A", target_col = "VN30",           scaling = "mean_center"),
  list(id = "SET2_CPI",   path = "data/NEW_WAY/CPI.xlsx",     group = "A", target_col = "CPI",            scaling = "mean_center"),
  list(id = "SET3_IIP",   path = "data/NEW_WAY/VNI.xlsx",     group = "B", target_col = "VNI",            scaling = "mean_center"),
  list(id = "SET4_RB",    path = "data/NEW_WAY/RB.xlsx",      group = "B", target_col = "price",          scaling = "mean_center"),
  list(id = "SET5_SP500", path = "data/NEW_WAY/SP500.xlsx",   group = "B", target_col = "Close",          scaling = "mean_center"),
  list(id = "SET6_DJI",   path = "data/NEW_WAY/DJI.xlsx",     group = "B", target_col = "Close",          scaling = "mean_center"),
  list(id = "SET7_NAS",   path = "data/NEW_WAY/Nasdaq.xlsx",  group = "B", target_col = "Close",          scaling = "mean_center"),
  list(id = "SET8_AQ",    path = "data/NEW_WAY/AQ.xlsx",      group = "A", target_col = "CO",             scaling = "mean_center"),
  list(id = "SET9_AE",    path = "data/NEW_WAY/AE.xlsx",      group = "A", target_col = "Appliances",     scaling = "mean_center"),
  list(id = "SET10_SC",   path = "data/NEW_WAY/SC.xlsx",      group = "B", target_col = "critical_temp",  scaling = "mean_center")
)

# ── Polynomial kernel rules (per group) ───────────────────────────────────────
#All dataset used 3 kerenl :<x, y>, (0.5<x,y> +0.5)^2 và  (0.5<x,y> +0.5)^3.
POLY_RULES <- list(
  A = list(
    PL1 = list(short = "PL1dot",          degree = 1, gamma = 1.0, coef0 = 0.0),
    #Change group A
    #PL2 = list(short = "PL2_x+0.5_sq",   degree = 2, gamma = 1.0, coef0 = 0.5),
    #PL3 = list(short = "PL3_x+0.5_cu",   degree = 3, gamma = 1.0, coef0 = 0.5)
    PL2 = list(short = "PL2_x+0.5_sq",   degree = 2, gamma = 0.5, coef0 = 0.5),
    PL3 = list(short = "PL3_x+0.5_cu",   degree = 3, gamma = 0.5, coef0 = 0.5)
  ),
  B = list(
    PL1 = list(short = "PL1dot",           degree = 1, gamma = 1.0, coef0 = 0.0),
    PL2 = list(short = "PL2_0.5x+0.5_sq", degree = 2, gamma = 0.5, coef0 = 0.5),
    PL3 = list(short = "PL3_0.5x+0.5_cu", degree = 3, gamma = 0.5, coef0 = 0.5)
  )
)

# ── Gaussian kernel rules ──────────────────────────────────────────────────────
# scale applied to rho2_base: sigma = 1 / (2 * scale * rho2_base)
GAUSSIAN_SCALES <- list(
  GA1 = list(short = "GA1_rho2exp",  scale = 1.00),
  GA2 = list(short = "GA2_0.90rho2", scale = 0.90),
  GA3 = list(short = "GA3_1.1rho2", scale = 1.10)
)

# ── Date column names to auto-detect and remove ────────────────────────────────
DATE_COL_NAMES <- c("Day", "Date", "DATE", "date", "ngay", "Ngay")

} # DR_CONFIG_LOCKED
