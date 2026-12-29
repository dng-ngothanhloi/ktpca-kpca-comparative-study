# Author: Thanh Do Van
# Maintainer: Loi Ngo Thanh
# Date: 2026-12-28
# Description: This script is used to perform the grid search for the KTPCA + LSTM model for the VN30 dataset.  It is used to find the optimal parameters for the KTPCA + LSTM model.
############################################################
# PART IV - KTPCA-LSTM GRID SEARCH
# File: 04_GRID_SEARCH.R
# Requires: KTPCA_OBJECTS.RData, 02_LSTM_UTILS.R, 03_VALIDATION.R
############################################################

if (!exists("CS_CONFIG_LOCKED") || !isTRUE(CS_CONFIG_LOCKED) ||
    !exists("cs_load_ktpca_objects", mode = "function")) {
  src_cs <- local({
    args <- commandArgs(trailingOnly = FALSE)
    f <- grep("^--file=", args, value = TRUE)
    if (length(f)) {
      return(dirname(normalizePath(sub("^--file=", "", f[[1]]))))
    }
    if (length(sys.frames()) && !is.null(sys.frames()[[1]]$ofile)) {
      return(dirname(normalizePath(sys.frames()[[1]]$ofile)))
    }
    getwd()
  })
  source(file.path(src_cs, "config_cs.R"), local = FALSE)
}

library(keras3)
library(tensorflow)

cs_ensure_kernel_dir()
lag_grid <- LSTM_LAG_GRID
batch_grid <- LSTM_BATCH_GRID
learning_grid <- LSTM_LEARNING_GRID

obj_file <- file.path(KERNEL_DIR, CS_ARTIFACT_FILES$objects)
utils_file <- file.path(SRC_DIR, "02_LSTM_UTILS.R")
valid_file <- file.path(SRC_DIR, "03_VALIDATION.R")
if (!all(file.exists(c(obj_file, utils_file, valid_file)))) {
  stop(
    "Missing input: ",
    paste(basename(c(obj_file, utils_file, valid_file)[!file.exists(c(obj_file, utils_file, valid_file))]), collapse = ", ")
  )
}
obj <- cs_load_ktpca_objects(obj_file)
list2env(obj, envir = .GlobalEnv)
KERNEL_ID <- obj$KernelId
SIGMA_KERNEL <- obj$Sigma
cs_ensure_kernel_dir()
source(utils_file)
source(valid_file)
for (fn in c("create_lstm_data", "build_lstm_model", "forecast_lstm", "validation_expanding_lstm")) {
  if (!exists(fn, mode="function")) stop("Function not found: ", fn)
}
X_tr <- as.matrix(X_tr); X_val <- as.matrix(X_val); Vd <- as.matrix(Vd)
Y_tr <- as.numeric(Y_tr); Y_val <- as.numeric(Y_val)
d <- ncol(Vd)
if (!(nrow(X_tr) == length(Y_tr) && nrow(X_val) == length(Y_val) &&
      ncol(X_tr) == ncol(X_val) && ncol(X_tr) == nrow(Vd) &&
      nrow(X_tr) > max(lag_grid) && nrow(X_val) > 0 &&
      all(is.finite(X_tr)) && all(is.finite(X_val)) &&
      all(is.finite(Y_tr)) && all(is.finite(Y_val)) && all(is.finite(Vd)))) {
  stop("Data or matrix dimensions are invalid")
}

grid <- expand.grid(Lag=lag_grid, BatchSize=batch_grid, LearningRate=learning_grid)
grid <- grid[order(grid$Lag, grid$BatchSize, grid$LearningRate), , drop=FALSE]
rownames(grid) <- NULL
n_combinations <- nrow(grid)
cat("\nGRID SEARCH KTPCA-LSTM | kernel:", KERNEL_ID,
    "| sigma:", cs_sigma_label(KERNEL_ID, SIGMA_KERNEL),
    "| d:", d, "| n_val:", nrow(X_val), "| combinations:", n_combinations, "\n")
print(grid)

GRID_FILE <- file.path(KERNEL_DIR, CS_ARTIFACT_FILES$grid)
BEST_FILE <- file.path(KERNEL_DIR, CS_ARTIFACT_FILES$summary)
FORECAST_FILE <- file.path(KERNEL_DIR, CS_ARTIFACT_FILES$val_forecasts)
PARAM_FILE <- file.path(KERNEL_DIR, CS_ARTIFACT_FILES$params)
CHECKPOINT_FILE <- file.path(KERNEL_DIR, CS_ARTIFACT_FILES$grid_ck)

# Chu ky cau hinh: khong resume nham bo du lieu hoac grid.
config <- list(X_tr=X_tr, Y_tr=Y_tr, X_val=X_val, Y_val=Y_val, Vd=Vd,
               kernel_id=KERNEL_ID, sigma=SIGMA_KERNEL, grid=grid,
               epochs=MAX_EPOCHS, patience=PATIENCE, seed=BASE_SEED)
sig_tmp <- tempfile(fileext=".rds")
saveRDS(config, sig_tmp, version=2)
signature <- unname(tools::md5sum(sig_tmp))
unlink(sig_tmp)
rm(config)

empty_results <- data.frame(Combination=integer(), Lag=integer(), BatchSize=integer(),
  LearningRate=numeric(), MaxEpochs=integer(), Patience=integer(),
  ValidationRMSE=numeric(), MeanEpochs=numeric(), TimeSeconds=numeric(),
  Status=character(), ErrorMessage=character(), stringsAsFactors=FALSE)
grid_results <- empty_results
best_rmse <- Inf
best_params <- NULL
best_forecasts <- NULL

if (RESUME_SEARCH && file.exists(CHECKPOINT_FILE)) {
  ck <- readRDS(CHECKPOINT_FILE)
  if (!identical(ck$signature, signature)) {
    stop("Checkpoint does not match the data or configuration. Rename the old grid_search_checkpoint.rds before running.")
  }
  grid_results <- ck$grid_results
  best_rmse <- ck$best_rmse
  best_params <- ck$best_params
  best_forecasts <- ck$best_forecasts
  cat("Loaded checkpoint. Successful combinations:", sum(grid_results$Status == "SUCCESS"), "\n")
}

save_outputs <- function() {
  # Luu checkpoint sau moi to hop. Dung file tam de giam nguy co hong file.
  ck <- list(signature=signature, grid_results=grid_results,
             best_rmse=best_rmse, best_params=best_params,
             best_forecasts=best_forecasts)
  tmp <- tempfile(pattern="grid_ck_", tmpdir=KERNEL_DIR, fileext=".rds")
  saveRDS(ck, tmp)
  if (file.exists(CHECKPOINT_FILE)) {
    if (!file.remove(CHECKPOINT_FILE)) stop("Cannot delete the old checkpoint")
  }
  if (!file.rename(tmp, CHECKPOINT_FILE)) stop("Cannot save the new checkpoint")
  write.csv(grid_results, GRID_FILE, row.names=FALSE)
  if (!is.null(best_params)) {
    out <- data.frame(
      Method="KTPCA-LSTM", KernelId=KERNEL_ID,
      Sigma=cs_sigma_label(KERNEL_ID, SIGMA_KERNEL), d=d,
      Lag=best_params$Lag, BatchSize=best_params$BatchSize,
      LearningRate=best_params$LearningRate, MaxEpochs=MAX_EPOCHS,
      Patience=PATIENCE, MeanEpochs=best_params$MeanEpochs,
      ValidationRMSE=best_rmse, TestRMSE=NA_real_,
      stringsAsFactors=FALSE)
    write.csv(out, BEST_FILE, row.names=FALSE)
    saveRDS(list(Method="KTPCA-LSTM", KernelId=KERNEL_ID, Sigma=SIGMA_KERNEL,
      SigmaLabel=cs_sigma_label(KERNEL_ID, SIGMA_KERNEL),
      BestLag=best_params$Lag, BestBatchSize=best_params$BatchSize,
      BestLearningRate=best_params$LearningRate,
      BestMaxEpochs=MAX_EPOCHS, BestPatience=PATIENCE,
      BestValidationRMSE=best_rmse, BestMeanEpochs=best_params$MeanEpochs,
      d=d, Vd=Vd), PARAM_FILE)
    if (!is.null(best_forecasts)) {
      write.csv(data.frame(Observation=seq_along(Y_val), Actual=Y_val,
        Forecast=best_forecasts, Error=Y_val-best_forecasts),
        FORECAST_FILE, row.names=FALSE)
    }
  }
}

run_start <- Sys.time()
for (k in seq_len(n_combinations)) {
  if (any(grid_results$Combination == k & grid_results$Status == "SUCCESS")) {
    cat("Skip completed combination:", k, "\n")
    next
  }
  current_lag <- grid$Lag[k]
  current_batch <- grid$BatchSize[k]
  current_lr <- grid$LearningRate[k]
  start_time <- Sys.time()
  cat("\n========================================\n")
  cat("GRID SEARCH", k, "/", n_combinations, "|", format(start_time, "%H:%M:%S"), "\n")
  cat("Lag:", current_lag, "Batch:", current_batch, "LR:", current_lr, "\n")
  flush.console()
  set.seed(BASE_SEED + k)
  tensorflow::tf$random$set_seed(as.integer(BASE_SEED + k))
  error_message <- ""
  validation_result <- tryCatch(
    validation_expanding_lstm(X_tr=X_tr, Y_tr=Y_tr, X_val=X_val, Y_val=Y_val,
      Vd=Vd, lag=current_lag, batch_size=current_batch,
      learning_rate=current_lr, max_epochs=MAX_EPOCHS, patience=PATIENCE),
    error=function(e) {
      error_message <<- conditionMessage(e)
      cat("VALIDATION ERROR:", error_message, "\n")
      NULL
    }
  )
  elapsed <- as.numeric(difftime(Sys.time(), start_time, units="secs"))
  current_rmse <- NA_real_
  current_epochs <- NA_real_
  current_status <- "FAILED"
  if (!is.null(validation_result)) {
    r <- validation_result$ValidationRMSE
    e <- validation_result$MeanEpochs
    f <- validation_result$Forecasts
    valid <- is.numeric(r) && length(r) == 1L && is.finite(r) && r >= 0 &&
      is.numeric(e) && length(e) == 1L && is.finite(e) &&
      is.numeric(f) && length(f) == length(Y_val) && all(is.finite(f))
    if (valid) {
      current_rmse <- as.numeric(r)
      current_epochs <- as.numeric(e)
      current_status <- "SUCCESS"
    } else {
      error_message <- "Validation returned invalid RMSE, epochs, or forecasts"
    }
  }
  row <- data.frame(Combination=k, Lag=current_lag, BatchSize=current_batch,
    LearningRate=current_lr, MaxEpochs=MAX_EPOCHS, Patience=PATIENCE,
    ValidationRMSE=current_rmse, MeanEpochs=current_epochs,
    TimeSeconds=elapsed, Status=current_status, ErrorMessage=error_message,
    stringsAsFactors=FALSE)
  grid_results <- grid_results[grid_results$Combination != k, , drop=FALSE]
  grid_results <- rbind(grid_results, row)
  grid_results <- grid_results[order(grid_results$Combination), , drop=FALSE]
  rownames(grid_results) <- NULL
  if (current_status == "SUCCESS" && current_rmse < best_rmse) {
    best_rmse <- current_rmse
    best_params <- row
    best_forecasts <- validation_result$Forecasts
    cat("NEW BEST RMSE:", best_rmse, "\n")
  }
  save_outputs()
  cat("Completed", k, "| Status:", current_status,
      "| RMSE:", current_rmse, "| Seconds:", round(elapsed, 2),
      "| Best:", best_rmse, "\n")
  flush.console()
  rm(validation_result)
  keras3::clear_session(free_memory=FALSE)
  gc(verbose=FALSE)
}

save_outputs()
cat("\nGRID SEARCH COMPLETED | minutes:",
    round(as.numeric(difftime(Sys.time(), run_start, units="mins")), 2), "\n")
print(grid_results)
if (is.null(best_params)) stop("No combination succeeded; see the ErrorMessage column in the CSV")
cat("\nBEST PARAMETERS:\n")
print(best_params)
cat("\nBEST VALIDATION RMSE:", best_rmse, "\n")
for (f in c(GRID_FILE, BEST_FILE, FORECAST_FILE, PARAM_FILE, CHECKPOINT_FILE)) {
  cat(basename(f), ":", file.exists(f), "\n")
}
cat("PART IV FINISHED SUCCESSFULLY\n")
