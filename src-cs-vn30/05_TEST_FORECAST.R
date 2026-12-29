# Author: Thanh Do Van
# Maintainer: Loi Ngo Thanh
# Date: 2026-12-28
# Description: This script is used to test the KTPCA + LSTM model for the VN30 dataset.
############################################################
# PHAN V: KTPCA-LSTM TEST EXPANDING WINDOW
# Vd: co dinh tu train; mu: co dinh tren train + validation
# Lag L: (F[t-L],...,F[t]) -> Y[t] (X[t] da biet)
# Y_test[t] chi duoc them vao cua so SAU khi du bao t.
############################################################

cs_step05_src_dir <- local({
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

if (!exists("CS_CONFIG_LOCKED") || !isTRUE(CS_CONFIG_LOCKED) ||
    !exists("cs_load_ktpca_objects", mode = "function")) {
  source(file.path(cs_step05_src_dir, "config_cs.R"), local = FALSE)
}

library(keras3)
library(tensorflow)

cs_ensure_kernel_dir()
obj_file <- file.path(KERNEL_DIR, CS_ARTIFACT_FILES$objects)
param_file <- file.path(KERNEL_DIR, CS_ARTIFACT_FILES$params)
utils_file <- file.path(SRC_DIR, "02_LSTM_UTILS.R")
final_file <- file.path(KERNEL_DIR, CS_ARTIFACT_FILES$summary)
forecast_file <- file.path(KERNEL_DIR, CS_ARTIFACT_FILES$test_forecasts)
checkpoint_file <- file.path(KERNEL_DIR, CS_ARTIFACT_FILES$test_ck)
required_files <- c(obj_file, param_file, utils_file, final_file)
if (!all(file.exists(required_files))) {
  stop("Missing file: ", paste(basename(required_files[!file.exists(required_files)]), collapse=", "))
}
obj <- cs_load_ktpca_objects(obj_file)
list2env(obj, envir = .GlobalEnv)
KERNEL_ID <- obj$KernelId
SIGMA_EXPECTED <- obj$Sigma
cs_ensure_kernel_dir()
source(utils_file)
params <- readRDS(param_file)

lstm_kernel_dir <- cs_lstm_kernel_dir(KERNEL_ID)
dir.create(lstm_kernel_dir, recursive = TRUE, showWarnings = FALSE)

X_tr <- as.matrix(X_tr); X_val <- as.matrix(X_val); X_test <- as.matrix(X_test)
Y_tr <- as.numeric(Y_tr); Y_val <- as.numeric(Y_val); Y_test <- as.numeric(Y_test)
Vd <- as.matrix(Vd)
lag <- as.integer(params$BestLag)
batch_size <- as.integer(params$BestBatchSize)
learning_rate <- as.numeric(params$BestLearningRate)
max_epochs <- as.integer(params$BestMaxEpochs)
patience <- as.integer(params$BestPatience)
d <- ncol(Vd)
n_test <- nrow(X_test)

# Reload saved models only when CLI sets --lstm-models reload.
lstm_model_mode <- cs_normalize_lstm_model_mode(CS_LSTM_MODEL_MODE)

if (identical(lstm_model_mode, "reload")) {
  missing_models <- vapply(
    seq_len(n_test),
    function(i) cs_lstm_model_path(i, KERNEL_ID),
    character(1)
  )
  missing_models <- missing_models[!file.exists(missing_models)]
  if (length(missing_models)) {
    stop(
      "Reload LSTM models failed for ", KERNEL_ID,
      ". Missing: ", paste(basename(missing_models), collapse = ", ")
    )
  }
}


###################
# So quan sat test
length(Y_test)

# So gia tri hop le
sum(is.finite(Y_test))

# So gia tri khong hop le
sum(!is.finite(Y_test))

# Vi tri cac gia tri khong hop le
which(!is.finite(Y_test))

###################

stopifnot(ncol(X_tr)==ncol(X_val), ncol(X_tr)==ncol(X_test),
          ncol(X_tr)==nrow(Vd), nrow(X_tr)==length(Y_tr),
          nrow(X_val)==length(Y_val), n_test==length(Y_test),
          n_test>0L, nrow(X_tr)+nrow(X_val)>lag,
          all(is.finite(X_tr)), all(is.finite(X_val)), all(is.finite(X_test)),
          all(is.finite(Y_tr)), all(is.finite(Y_val)), all(is.finite(Y_test)),
          all(is.finite(Vd)), lag>=1L, batch_size>=1L, max_epochs>=1L,
          patience>=0L, is.finite(learning_rate), learning_rate>0,
          identical(as.character(params$KernelId), as.character(KERNEL_ID)),
          isTRUE(all.equal(params$Vd, Vd, tolerance=1e-10)))
if (cs_is_gaussian(KERNEL_ID)) {
  stopifnot(isTRUE(all.equal(as.numeric(params$Sigma), as.numeric(SIGMA_EXPECTED))))
}

# Giam chieu dung cung mean va Vd, KHONG tai uoc luong kernel.
X_tr_val <- rbind(X_tr, X_val)
Y_tr_val <- c(Y_tr, Y_val)
mu_tr_val <- colMeans(X_tr_val)
F_tr_val <- sweep(X_tr_val, 2, mu_tr_val, "-") %*% Vd
F_test <- sweep(X_test, 2, mu_tr_val, "-") %*% Vd
F_all <- rbind(F_tr_val, F_test)
Y_all <- c(Y_tr_val, Y_test)
n_pretest <- nrow(F_tr_val)

# Chu ky cua du lieu + tham so de khong resume nham.
sig_data <- list(X_tr=X_tr, X_val=X_val, X_test=X_test,
  Y_tr=Y_tr, Y_val=Y_val, Y_test=Y_test, Vd=Vd,
  lag=lag, batch=batch_size, lr=learning_rate,
  epochs=max_epochs, patience=patience, kernel_id=KERNEL_ID,
  sigma=SIGMA_EXPECTED, seed=BASE_SEED)
sig_tmp <- tempfile(fileext=".rds")
saveRDS(sig_data, sig_tmp, version=2)
signature <- unname(tools::md5sum(sig_tmp))
unlink(sig_tmp)
rm(sig_data)

pred_test <- rep(NA_real_, n_test)
epochs_used <- rep(NA_integer_, n_test)
seconds_used <- rep(NA_real_, n_test)
if (identical(lstm_model_mode, "reload") && file.exists(forecast_file)) {
  prev_fc <- read.csv(forecast_file, stringsAsFactors = FALSE)
  if (nrow(prev_fc) == n_test && "EpochsUsed" %in% names(prev_fc)) {
    epochs_used <- as.integer(prev_fc$EpochsUsed)
  }
}
if (identical(lstm_model_mode, "override") && RESUME_TEST && file.exists(checkpoint_file)) {
  ck <- readRDS(checkpoint_file)
  if (!identical(ck$signature, signature)) {
    stop("Checkpoint does not match. Rename the old test_forecast_checkpoint.rds before running.")
  }
  stopifnot(length(ck$pred_test)==n_test)
  pred_test <- ck$pred_test
  epochs_used <- ck$epochs_used
  seconds_used <- ck$seconds_used
  cat("Resumed:", sum(is.finite(pred_test)), "/", n_test, "\n")
}

save_progress <- function() {
  ck <- list(signature=signature, pred_test=pred_test,
             epochs_used=epochs_used, seconds_used=seconds_used)
  tmp <- tempfile(pattern="test_ck_", tmpdir=KERNEL_DIR, fileext=".rds")
  saveRDS(ck, tmp)
  if (file.exists(checkpoint_file) && !file.remove(checkpoint_file)) {
    stop("Cannot replace the old checkpoint; check file permissions")
  }
  if (!file.rename(tmp, checkpoint_file)) stop("Cannot save checkpoint")
  write.csv(data.frame(TestObservation=seq_len(n_test), Actual=Y_test,
    Forecast=pred_test, Error=Y_test-pred_test,
    EpochsUsed=epochs_used, TimeSeconds=seconds_used),
    forecast_file, row.names=FALSE)
}

cat("\nSTART TEST EXPANDING WINDOW KTPCA-LSTM\n")
cat("Kernel:", KERNEL_ID, "| Sigma:", cs_sigma_label(KERNEL_ID, SIGMA_EXPECTED),
    "| d:", d, "| lag:", lag,
    "| batch:", batch_size, "| learning rate:", learning_rate, "\n")
cat("Train + validation:", n_pretest, "| Test:", n_test, "\n")
cat("LSTM model mode:", lstm_model_mode, "| store:", lstm_kernel_dir, "\n")

for (i in seq_len(n_test)) {
  model_path <- cs_lstm_model_path(i, KERNEL_ID)
  if (identical(lstm_model_mode, "override") && is.finite(pred_test[i]) && file.exists(model_path)) {
    cat("Skip completed test observation", i, "\n")
    next
  }
  t0 <- Sys.time()
  cat("\nTest observation", i, "/", n_test, "\n")
  flush.console()

  # Cua so huan luyen chi gom cac Y da quan sat truoc i.
  train_end <- n_pretest + i - 1L
  F_window <- F_all[seq_len(train_end), , drop=FALSE]
  Y_window <- Y_all[seq_len(train_end)]
  lstm_data <- create_lstm_data(F_window, Y_window, lag)
  expected_dim <- c(train_end-lag, lag+1L, d)
  if (!identical(as.integer(dim(lstm_data$X)), as.integer(expected_dim))) {
    stop("LSTM input shape is wrong at i=", i, "; actual=",
         paste(dim(lstm_data$X), collapse="x"), "; expected=",
         paste(expected_dim, collapse="x"))
  }
  if (length(lstm_data$Y) != train_end-lag ||
      !all(is.finite(lstm_data$X)) || !all(is.finite(lstm_data$Y))) {
    stop("LSTM data is invalid at i=", i)
  }
  cat("LSTM train shape:", paste(dim(lstm_data$X), collapse=" x "), "\n")

  keras3::clear_session(free_memory=FALSE)
  if (identical(lstm_model_mode, "reload")) {
    cat("Reload LSTM model:", model_path, "\n")
    flush.console()
    model <- load_lstm_model(model_path)
    history <- NULL
    es <- NULL
    if (!is.finite(epochs_used[i])) epochs_used[i] <- NA_integer_
  } else {
    set.seed(BASE_SEED+i)
    tensorflow::tf$random$set_seed(as.integer(BASE_SEED+i))
    model <- build_lstm_model(n_features=d, lag=lag, learning_rate=learning_rate)
    es <- keras3::callback_early_stopping(
      monitor="loss", patience=patience, restore_best_weights=TRUE)
    cat("Training LSTM...\n")
    flush.console()
    # QUAN TRONG: DUNG TENSOR 3 CHIEU DA GIAM CHIEU,
    # KHONG dung X_tr_val hoac convert_to_tensor(X_tr_val).

    ############################################################
    # CONVERT KTPCA-LSTM DATA TO TENSORFLOW TENSORS
    ############################################################

    # Bao dam du lieu la mang so
    X_lstm <- array(
      as.numeric(lstm_data$X),
      dim = dim(lstm_data$X)
    )

    Y_lstm <- as.numeric(lstm_data$Y)

    # Chuyen sang TensorFlow tensor
    X_tensor <- tensorflow::tf$convert_to_tensor(
      X_lstm,
      dtype = tensorflow::tf$float32
    )

    Y_tensor <- tensorflow::tf$convert_to_tensor(
      Y_lstm,
      dtype = tensorflow::tf$float32
    )

    ############################################################
    # CHECK TENSOR DIMENSIONS
    ############################################################

    cat("\nTensorFlow input shape:\n")
    print(X_tensor$shape)

    cat("TensorFlow target shape:\n")
    print(Y_tensor$shape)

    ############################################################
    # TRAIN LSTM
    ############################################################

    cat("\nStarted to Train the LSTM Model\n")
    flush.console()

    history <- model$fit(
      x = X_tensor,
      y = Y_tensor,
      epochs = max_epochs,
      batch_size = batch_size,
      callbacks = list(es),
      verbose = 0
    )

    cat("Complete LSTM training\n")
    flush.console()
    #######################

    ############################################################
    # GET TRAINING HISTORY - KERAS3
    ############################################################

    # Get loss from Python Keras History  
    losses <- reticulate::py_to_r(
      history$history[["loss"]]
    )

    # Kiem tra
    if (is.null(losses) || length(losses) == 0L) {
      stop(
        paste(
          "Loss history not found at test observation",
          i
        )
      )
    }

    # So epochs thuc te da huan luyen
    epochs_used[i] <- length(losses)

    cat(
      "Training successful. Number of epochs:",
      epochs_used[i],
      "\n"
    )

    flush.console()
    save_lstm_model(model, model_path)
    cat("Saved LSTM model:", model_path, "\n")
  }

  # lag factors through the window + current factor is known.
  seq_forecast <- rbind(tail(F_window, lag), F_test[i, , drop=FALSE])
  stopifnot(nrow(seq_forecast)==lag+1L, ncol(seq_forecast)==d)
  pred_test[i] <- as.numeric(forecast_lstm(model, seq_forecast))[1]
  if (!is.finite(pred_test[i])) stop("Invalid forecast at i=", i)
  seconds_used[i] <- as.numeric(difftime(Sys.time(), t0, units="secs"))
  rm(model, history, es, lstm_data)
  keras3::clear_session(free_memory=FALSE)
  if (i %% 10L == 0L) gc(verbose=FALSE)
  save_progress()
  cat("Forecast:", pred_test[i], "| Actual:", Y_test[i],
      "| Epochs:", epochs_used[i], "| Seconds:", round(seconds_used[i], 2), "\n")
  flush.console()
}

manifest <- data.frame(
  KernelId = KERNEL_ID,
  TestObservation = seq_len(n_test),
  ModelFile = vapply(seq_len(n_test), function(i) basename(cs_lstm_model_path(i, KERNEL_ID)), character(1)),
  Lag = lag,
  d = d,
  Mode = lstm_model_mode,
  RunId = RUN_ID,
  SavedAt = format(Sys.time(), "%Y-%m-%d %H:%M:%S"),
  stringsAsFactors = FALSE
)
write.csv(manifest, file.path(lstm_kernel_dir, CS_ARTIFACT_FILES$lstm_manifest), row.names = FALSE)

if (!all(is.finite(pred_test))) stop("Some test observations have not been forecast")
test_rmse <- sqrt(mean((Y_test-pred_test)^2))
test_mae <- mean(abs(Y_test-pred_test))

# Protect the optimal parameters of Step 04; only add test metrics.
final_result <- read.csv(final_file, stringsAsFactors=FALSE)
if (nrow(final_result)!=1L ||
    !all(c("Lag", "BatchSize", "LearningRate", "TestRMSE") %in% names(final_result))) {
  stop("run_summary.csv has an invalid structure")
}
if (!(final_result$Lag[1]==lag && final_result$BatchSize[1]==batch_size &&
      isTRUE(all.equal(final_result$LearningRate[1], learning_rate)))) {
  stop("Step 04 parameters do not match best_lstm_params.rds")
}

final_result$TestRMSE <- test_rmse
final_result$TestMAE <- test_mae
final_result$TestObservations <- n_test
final_result$TestMeanEpochs <- mean(epochs_used)
write.csv(final_result, final_file, row.names=FALSE)
cat("\nTEST COMPLETED | RMSE:", test_rmse, "| MAE:", test_mae, "\n")
cat("Forecast file:", forecast_file, "\nFinal file:", final_file, "\n")
