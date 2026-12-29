# Author: Thanh Do Van
# Maintainer: Loi Ngo Thanh
# Date: 2026-12-28
# Description: This script is used to configure the VN30 KTPCA-LSTM case-study. 
############################################################
# VN30 KTPCA-LSTM case-study config  (edit this file to change a run)
#
# HOW TO RUN (from the project root)
#   Rscript src-cs-vn30/vn30_experiment_forecasting.R --help
#   Rscript src-cs-vn30/vn30_experiment_forecasting.R --kernels all --steps 01,04,05,06 --sigma-lock TRUE
#   Rscript src-cs-vn30/vn30_experiment_forecasting.R --kernels all --steps 05 --lstm-models reload
# Version lock: src-cs-vn30/env/r-packages.txt and requirements.txt
#
# THE SIX STEPS
#   01  01_KTPCA_SETUP.R       KTPCA on features: split, kernel, d at CER,
#                              write ktpca_objects.rds.  CLI: --steps 01
#   02  02_LSTM_UTILS.R        Library only (create_lstm_data, build/train/
#                              forecast LSTM).  Not a CLI step.  04 and 05
#                              source this file automatically.
#   03  03_VALIDATION.R        Library only (expanding-window validation RMSE).
#                              Not a CLI step.  04 sources this file.
#   04  04_GRID_SEARCH.R       LSTM hyperparameter grid on validation.
#                              Picks the best lag/batch/lr *inside one kernel*.
#                              Does not choose among PL1..GA3.  CLI: --steps 04
#   05  05_TEST_FORECAST.R     Expanding-window test forecasts (37 points).
#                              Writes test_forecasts.csv and saves one LSTM
#                              model per test day under artifacts/cs_vn30/lstm/.
#                              CLI: --steps 05
#                              --lstm-models override|reload
#   06  06_BUILD_LSTMF_AND_DM.R  Join the six test_forecasts.csv files, then
#                              Diebold-Mariano (h=1, power=2) + Holm.
#                              CLI: --steps 06
#
# Why --steps is 01,04,05,06 not 01,02,03,04,05,06
#   02 and 03 have no file I/O of their own.  Listing them on the CLI would
#   only source libraries with nothing to run.  The orchestrator still runs
#   all six files: 02+03 are pulled in by 04 (and 02 by 05).
#
# There is NO "best kernel" selector in this tree.
#   04 only minimises validation RMSE over the LSTM grid for the current
#   KERNEL_ID.  Across kernels, 06 reports pairwise DM+Holm on test errors.
#   kernel_summary.csv / TestRMSE can be ranked by hand; code never writes
#   a winner.  Holm significant=FALSE means equal MSE is not rejected.
#
# SIGMA_LOCK
#   TRUE  use SIGMA_LOCKED (VN30 stored LSTM runs).  Do not use on DJI/SP500.
#   FALSE RULE (1): rho2 = mean 1-NN squared distance among *columns* of
#         mean-centered original X, on the first floor(RHO2_TRAIN_RATIO * n)
#         rows (90% of raw X, *before* dropping row 1 to align Y).
#         Y (returns) is the target and is not used in rho2.
#         sigma = round(1 / (2 * GAUSSIAN_SCALES[id] * rho2), 7)
#         On current VN30.xlsx this recovers GA3 = SIGMA_KERNEL_VN30.
#
# Code runs if TARGET_COL exists after dropping Date.  Locked sigmas are
# VN30-only; other workbooks must use SIGMA_LOCK <- FALSE.
#
# Base CLI (uses the CONSTANTS below, including SIGMA_LOCK):
#   Rscript src-cs-vn30/vn30_experiment_forecasting.R
# is the same as --kernels all --steps 01,04,05,06
############################################################

cs_locate_src_dir <- function() {
  if (exists("SRC_DIR", inherits = TRUE) &&
      is.character(SRC_DIR) && length(SRC_DIR) == 1L &&
      file.exists(file.path(SRC_DIR, "config_cs.R"))) {
    return(normalizePath(SRC_DIR))
  }
  ofile <- NULL
  args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", args, value = TRUE)
  if (length(file_arg)) {
    ofile <- sub("^--file=", "", file_arg[[1]])
  }
  if (is.null(ofile) && length(sys.frames())) {
    for (i in rev(seq_along(sys.frames()))) {
      if (!is.null(sys.frames()[[i]]$ofile)) {
        ofile <- sys.frames()[[i]]$ofile
        break
      }
    }
  }
  if (!is.null(ofile) && nzchar(ofile) && file.exists(ofile)) {
    d <- dirname(normalizePath(ofile))
    if (file.exists(file.path(d, "config_cs.R"))) return(d)
    nested <- file.path(d, "src-cs-vn30")
    if (file.exists(file.path(nested, "config_cs.R"))) return(nested)
  }
  wd <- getwd()
  if (file.exists(file.path(wd, "config_cs.R"))) return(normalizePath(wd))
  nested <- file.path(wd, "src-cs-vn30")
  if (file.exists(file.path(nested, "config_cs.R"))) return(normalizePath(nested))
  stop("Cannot locate src-cs-vn30/config_cs.R")
}

if (!exists("SRC_DIR") || !is.character(SRC_DIR) || !length(SRC_DIR)) {
  SRC_DIR <- cs_locate_src_dir()
}
if (!exists("PROJECT_ROOT") || !is.character(PROJECT_ROOT) || !length(PROJECT_ROOT)) {
  PROJECT_ROOT <- dirname(SRC_DIR)
}

# Link the locked baseline environment when renv/library or .venv exists.
# Host libraries remain in use on a machine that has not restored that stack.
cs_activate_baseline_env <- file.path(SRC_DIR, "env", "activate.R")
if (file.exists(cs_activate_baseline_env) &&
    !isTRUE(get0("CS_ENV_ACTIVATED", ifnotfound = FALSE))) {
  source(cs_activate_baseline_env, local = FALSE)
}

############################################################
# CONSTANTS — edit these; CLI flags override SIGMA_LOCK / kernels / steps
############################################################

# Workbook file name.  Searched in SRC_DIR, SRC_DIR, data/NEW_WAY/.
# Examples: "VN30.xlsx", "DJI.xlsx", "SP500.xlsx"
if (!exists("DATA_FILE")) DATA_FILE <- "VN30.xlsx"

# Target price column (Y).  Date is dropped first.  Then this name is Y;
# every other numeric column is X.  VN30: "VN30".  DJI/SP500: "Close".
# "" = first remaining column.
if (!exists("TARGET_COL")) TARGET_COL <- "VN30"

# Optional full path.  Leave "" to resolve DATA_FILE automatically.
if (!exists("DATA_PATH")) DATA_PATH <- ""

# Output root.  Each run writes ARTIFACTS_DIR / RUN_ID / {kernel}/
if (!exists("ARTIFACTS_DIR")) {
  ARTIFACTS_DIR <- file.path(PROJECT_ROOT, "artifacts", "cs_vn30")
}

# Kernels for --kernels all.  Subset here to run fewer kernels.
if (!exists("KERNEL_LIST")) {
  KERNEL_LIST <- c("PL1", "PL2", "PL3", "GA1", "GA2", "GA3")
}
KERNEL_IDS <- KERNEL_LIST

# TRUE = SIGMA_LOCKED (VN30 LSTM archive).  FALSE = RULE (1) from this workbook.
if (!exists("SIGMA_LOCK")) {
  env_lock <- Sys.getenv("CS_SIGMA_LOCK", unset = "")
  SIGMA_LOCK <- if (nzchar(env_lock)) toupper(env_lock) %in% c("TRUE", "1", "YES") else TRUE
}

# Locked GA3 bandwidth on VN30.xlsx (kernlab rbfdot sigma).
if (!exists("SIGMA_KERNEL_VN30")) SIGMA_KERNEL_VN30 <- 0.0004399

# Locked GA1/GA2/GA3.  GA3 uses SIGMA_KERNEL_VN30.  Ignored when SIGMA_LOCK is FALSE
# and ignored for PL*.  G2 lock 0.0005378 vs RULE (1) 0.0005376 (2e-7).
if (!exists("SIGMA_LOCKED")) {
  SIGMA_LOCKED <- c(GA1 = 0.0004839, GA2 = 0.0005378, GA3 = SIGMA_KERNEL_VN30)
}

# Prefix fraction of *original* X rows for RULE (1) rho2.
if (!exists("RHO2_TRAIN_RATIO")) RHO2_TRAIN_RATIO <- 0.90
# sigma = 1 / (2 * scale * rho2).  GA2 scale 0.90 = 90% of rho2, not 90% sample.
if (!exists("GAUSSIAN_SCALES")) {
  GAUSSIAN_SCALES <- c(GA1 = 1.00, GA2 = 0.90, GA3 = 1.10)
}
# kernlab::polydot(degree, scale, offset).  PL* ignore SIGMA_LOCK / SIGMA_LOCKED.
if (!exists("POLY_RULES")) {
  POLY_RULES <- list(
    PL1 = list(degree = 1, scale = 1.0, offset = 0.0),
    PL2 = list(degree = 2, scale = 0.5, offset = 0.5),
    PL3 = list(degree = 3, scale = 0.5, offset = 0.5)
  )
}
# CER threshold for d: first k with cumsum(eigenvalues)/sum >= this value.
if (!exists("VAR_THRESHOLD")) VAR_THRESHOLD <- 0.75
# Time-order split of the 365 return-aligned rows (after dropping X row 1).
# Test size = remainder (here 292 / 36 / 37).
if (!exists("SPLIT_TRAIN")) SPLIT_TRAIN <- 0.80
if (!exists("SPLIT_VAL")) SPLIT_VAL <- 0.10
if (!exists("BASE_SEED")) BASE_SEED <- 123L
# 04 grid: 2 x 2 x 2 = 8 LSTM combinations.  Best by validation RMSE only.
if (!exists("LSTM_LAG_GRID")) LSTM_LAG_GRID <- c(5L, 10L)
if (!exists("LSTM_BATCH_GRID")) LSTM_BATCH_GRID <- c(16L, 32L)
if (!exists("LSTM_LEARNING_GRID")) LSTM_LEARNING_GRID <- c(0.001, 0.0005)
if (!exists("MAX_EPOCHS")) MAX_EPOCHS <- 100L
if (!exists("PATIENCE")) PATIENCE <- 10L
# Resume 04/05 from checkpoint files in KERNEL_DIR if the MD5 signature matches.
if (!exists("RESUME_SEARCH")) RESUME_SEARCH <- TRUE
if (!exists("RESUME_TEST")) RESUME_TEST <- TRUE
# Step 05 model store:
#   override = train and replace latest models (default)
#   reload   = forecast from saved models; enabled only by CLI
if (!exists("CS_LSTM_MODEL_MODE")) CS_LSTM_MODEL_MODE <- "override"
# Dropped if present (NEW_WAY VN30/DJI have Date; SP500 currently does not).
if (!exists("DATE_COL_NAMES")) {
  DATE_COL_NAMES <- c("Day", "Date", "DATE", "date", "ngay", "Ngay")
}

# Folder name for one experiment.
#   --steps 01 or full pipeline: new timestamp unless --run-id / CS_RUN_ID
#   --steps 04, 05, 06 only: reuse latest run under ARTIFACTS_DIR
#     unless --run-id is given.
if (!exists("RUN_ID") || !is.character(RUN_ID) || !nzchar(RUN_ID)) {
  env_run <- Sys.getenv("CS_RUN_ID", unset = "")
  RUN_ID <- if (nzchar(env_run)) env_run else ""
}

# Current kernel when a step is sourced.  Override with CS_KERNEL_ID or --kernels.
if (!exists("KERNEL_ID")) {
  env_k <- Sys.getenv("CS_KERNEL_ID", unset = "")
  KERNEL_ID <- if (nzchar(env_k)) env_k else KERNEL_LIST[[1]]
}

cs_resolve_data_path <- function(data_file = DATA_FILE, data_path = DATA_PATH) {
  if (is.character(data_path) && length(data_path) == 1L && nzchar(data_path) &&
      file.exists(data_path)) {
    return(normalizePath(data_path))
  }
  candidates <- c(
    file.path(SRC_DIR, data_file),
    file.path(PROJECT_ROOT, "data", "NEW_WAY", data_file),
    file.path(PROJECT_ROOT, "data", data_file)
  )
  hit <- candidates[file.exists(candidates)]
  if (!length(hit)) {
    stop(
      "DATA_FILE not found: ", data_file,
      "\nLooked in: ", paste(candidates, collapse = " | ")
    )
  }
  normalizePath(hit[[1]])
}

DATA_PATH <- cs_resolve_data_path()

CS_ARTIFACT_FILES <- list(
  objects = "ktpca_objects.rds",
  eigenvalues = "eigenvalues.csv",
  reduced = "ktpca_reduced.xlsx",
  grid = "grid_search_results.csv",
  params = "best_lstm_params.rds",
  val_forecasts = "validation_forecasts.csv",
  summary = "run_summary.csv",
  grid_ck = "grid_search_checkpoint.rds",
  test_forecasts = "test_forecasts.csv",
  test_ck = "test_forecast_checkpoint.rds",
  lstm_manifest = "model_manifest.csv"
)

rho2_1nn <- function(mat) {
  mat <- as.matrix(mat)
  if (nrow(mat) < 2L) stop("[rho2_1nn] Need at least 2 rows")
  d2 <- as.matrix(stats::dist(mat, method = "euclidean"))^2
  diag(d2) <- Inf
  mean(apply(d2, 1L, min))
}

cs_refresh_paths <- function() {
  SRC_DIR <<- cs_locate_src_dir()
  PROJECT_ROOT <<- dirname(SRC_DIR)
  if (!exists("ARTIFACTS_DIR") || !is.character(ARTIFACTS_DIR) || !length(ARTIFACTS_DIR)) {
    ARTIFACTS_DIR <<- file.path(PROJECT_ROOT, "artifacts", "cs_vn30")
  }
  RUN_DIR <<- file.path(ARTIFACTS_DIR, RUN_ID)
  KERNEL_DIR <<- file.path(RUN_DIR, KERNEL_ID)
  COMPARE_DIR <<- file.path(RUN_DIR, "compare")
  LSTM_MODEL_DIR <<- file.path(ARTIFACTS_DIR, "lstm")
  invisible(list(
    src = SRC_DIR,
    artifacts = ARTIFACTS_DIR,
    run = RUN_DIR,
    kernel = KERNEL_DIR,
    compare = COMPARE_DIR,
    lstm = LSTM_MODEL_DIR
  ))
}

cs_lstm_kernel_dir <- function(kernel_id = KERNEL_ID) {
  cs_refresh_paths()
  file.path(LSTM_MODEL_DIR, kernel_id)
}

cs_lstm_model_path <- function(i, kernel_id = KERNEL_ID) {
  file.path(cs_lstm_kernel_dir(kernel_id), sprintf("lstm_test_%02d.keras", as.integer(i)))
}

cs_normalize_lstm_model_mode <- function(mode) {
  mode <- tolower(trimws(as.character(mode)[[1]]))
  if (mode %in% c("override", "latest")) return("override")
  if (mode %in% c("reload", "existing")) return("reload")
  stop("LSTM model mode must be override or reload")
}

cs_ensure_kernel_dir <- function() {
  cs_refresh_paths()
  dir.create(KERNEL_DIR, recursive = TRUE, showWarnings = FALSE)
  dir.create(COMPARE_DIR, recursive = TRUE, showWarnings = FALSE)
  KERNEL_DIR
}

cs_read_vn30 <- function(path = DATA_PATH, target_col = TARGET_COL) {
  if (!file.exists(path)) stop("Workbook not found: ", path)
  df <- as.data.frame(readxl::read_excel(path))
  drop <- names(df) %in% DATE_COL_NAMES | tolower(names(df)) %in% tolower(DATE_COL_NAMES)
  df <- df[, !drop, drop = FALSE]
  if (ncol(df) < 2L) stop("Workbook must have a target column and at least one feature")
  nms <- names(df)
  if (is.null(target_col) || !nzchar(as.character(target_col)[1])) {
    j <- 1L
  } else {
    hit <- which(tolower(nms) == tolower(as.character(target_col)[1]))
    if (!length(hit)) {
      stop(
        "TARGET_COL '", target_col, "' not in ", basename(path),
        " after dropping Date. Columns: ", paste(nms, collapse = ", ")
      )
    }
    j <- hit[[1]]
  }
  y_price <- as.numeric(df[[j]])
  x_raw <- as.matrix(df[, -j, drop = FALSE])
  storage.mode(x_raw) <- "double"
  if (any(!is.finite(y_price))) {
    stop("Non-finite values in target column ", nms[[j]])
  }
  if (any(!is.finite(x_raw))) {
    stop("Non-finite values in feature columns of ", basename(path))
  }
  list(
    y_price = y_price,
    x_raw = x_raw,
    n_obs = nrow(df),
    p = ncol(x_raw),
    path = path,
    target_col = nms[[j]]
  )
}

cs_is_poly <- function(kernel_id) {
  kernel_id %in% names(POLY_RULES)
}

cs_is_gaussian <- function(kernel_id) {
  kernel_id %in% names(GAUSSIAN_SCALES)
}

cs_rho2_rule1 <- function(x_raw) {
  x_raw <- as.matrix(x_raw)
  n <- nrow(x_raw)
  n_tr <- floor(RHO2_TRAIN_RATIO * n)
  if (n_tr < 2L) stop("RULE (1) train size too small: ", n_tr)
  x_tr <- x_raw[seq_len(n_tr), , drop = FALSE]
  x_c <- sweep(x_tr, 2L, colMeans(x_tr), "-")
  rho2_1nn(t(x_c))
}

cs_resolve_sigma <- function(x_raw, kernel_id = KERNEL_ID, sigma_lock = SIGMA_LOCK) {
  if (cs_is_poly(kernel_id)) return(NA_real_)
  if (!cs_is_gaussian(kernel_id)) stop("Unknown KERNEL_ID: ", kernel_id)
  if (isTRUE(sigma_lock)) {
    s <- unname(SIGMA_LOCKED[[kernel_id]])
    if (!is.finite(s)) stop("No locked sigma for ", kernel_id)
    return(as.numeric(s))
  }
  rho2 <- cs_rho2_rule1(x_raw)
  scale <- unname(GAUSSIAN_SCALES[[kernel_id]])
  round(1 / (2 * scale * rho2), 7)
}

cs_sigma_label <- function(kernel_id, sigma) {
  if (cs_is_poly(kernel_id)) {
    cfg <- POLY_RULES[[kernel_id]]
    return(sprintf(
      "poly(degree=%s,scale=%s,offset=%s)",
      cfg$degree, cfg$scale, cfg$offset
    ))
  }
  format(as.numeric(sigma), scientific = FALSE, digits = 8)
}

cs_kernel_object <- function(kernel_id, sigma) {
  if (cs_is_poly(kernel_id)) {
    cfg <- POLY_RULES[[kernel_id]]
    return(kernlab::polydot(
      degree = cfg$degree,
      scale = cfg$scale,
      offset = cfg$offset
    ))
  }
  if (!is.finite(sigma) || sigma <= 0) {
    stop("Invalid Gaussian sigma for ", kernel_id, ": ", sigma)
  }
  kernlab::rbfdot(sigma = sigma)
}

cs_load_ktpca_objects <- function(path = file.path(KERNEL_DIR, CS_ARTIFACT_FILES$objects)) {
  if (!file.exists(path)) stop("Missing KTPCA objects: ", path)
  obj <- readRDS(path)
  required <- c(
    "X_tr", "Y_tr", "X_val", "Y_val", "X_test", "Y_test",
    "mu_tr", "V", "Vd", "d", "F_tr", "KernelId"
  )
  missing <- setdiff(required, names(obj))
  if (length(missing)) stop("ktpca_objects.rds missing: ", paste(missing, collapse = ", "))
  obj
}

cs_write_run_config <- function() {
  cs_refresh_paths()
  dir.create(RUN_DIR, recursive = TRUE, showWarnings = FALSE)
  lines <- c(
    "{",
    sprintf('  "run_id": "%s",', RUN_ID),
    sprintf('  "data_file": "%s",', DATA_FILE),
    sprintf('  "data_path": "%s",', gsub("\\\\", "/", DATA_PATH)),
    sprintf('  "target_col": "%s",', TARGET_COL),
    sprintf('  "sigma_lock": %s,', if (isTRUE(SIGMA_LOCK)) "true" else "false"),
    sprintf('  "sigma_kernel_vn30": %s,', SIGMA_KERNEL_VN30),
    sprintf('  "rho2_train_ratio": %s,', RHO2_TRAIN_RATIO),
    sprintf('  "cer": %s,', VAR_THRESHOLD),
    sprintf('  "split_train": %s,', SPLIT_TRAIN),
    sprintf('  "split_val": %s,', SPLIT_VAL),
    sprintf('  "kernel_list": [%s],', paste(sprintf('"%s"', KERNEL_LIST), collapse = ", ")),
    sprintf('  "base_seed": %s', as.integer(BASE_SEED)),
    "}"
  )
  writeLines(lines, file.path(RUN_DIR, "run_config.json"))
}

cs_refresh_paths()
CS_CONFIG_LOCKED <- TRUE
