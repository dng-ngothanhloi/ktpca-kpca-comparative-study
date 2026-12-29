# Author: Thanh Do Van
# Maintainer: Loi Ngo Thanh
# Date: 2026-12-28
# Description: This script is used to validate the KTPCA + LSTM model for the VN30 dataset.
# PART III: EXPANDING WINDOW VALIDATION
# KTPCA + LSTM + EARLY STOPPING
############################################################

validation_expanding_lstm <- function(
    X_tr,
    Y_tr,
    X_val,
    Y_val,
    Vd,
    lag = 5,
    batch_size = 16,
    learning_rate = 0.001,
    max_epochs = 50,
    patience = 5
) {
  
  X_tr <- as.matrix(X_tr)
  X_val <- as.matrix(X_val)
  Vd <- as.matrix(Vd)
  
  Y_tr <- as.numeric(Y_tr)
  Y_val <- as.numeric(Y_val)
  
  d <- ncol(Vd)
  n_val <- nrow(X_val)
  
  # validate the data
  stopifnot(
    ncol(X_tr) == ncol(X_val),
    ncol(X_tr) == nrow(Vd),
    nrow(X_tr) == length(Y_tr),
    n_val == length(Y_val),
    nrow(X_tr) > lag,
    lag >= 1,
    all(is.finite(X_tr)),
    all(is.finite(X_val)),
    all(is.finite(Y_tr)),
    all(is.finite(Y_val))
  )
  
  pred_val <- rep(NA_real_, n_val)
  epochs_used <- integer(n_val)
  
  cat("\n======================================\n")
  cat("START VALIDATION\n")
  cat("Lag =", lag, "\n")
  cat("Batch =", batch_size, "\n")
  cat("LR =", learning_rate, "\n")
  cat("Validation observations =", n_val, "\n")
  cat("======================================\n")
  
  ##########################################################
  # EXPANDING WINDOW LOOP
  ##########################################################
  
  for (i in seq_len(n_val)) {
    
    start_time <- Sys.time()
    
    cat(
      "\nValidation Observation:",
      i, "/", n_val, "\n"
    )
    
    # 1. Xay dung cua so hien tai
    if (i == 1) {
      
      X_window <- X_tr
      Y_window <- Y_tr
      
    } else {
      
      X_window <- rbind(
        X_tr,
        X_val[seq_len(i-1), , drop = FALSE]
      )
      
      Y_window <- c(
        Y_tr,
        Y_val[seq_len(i-1)]
      )
    }
    
    # 2. Cap nhat mean
    mu_i <- colMeans(X_window)
    
    # 3. Giam chieu cua so bang Vd co dinh
    F_window <- sweep(
      X_window, 2, mu_i, "-"
    ) %*% Vd
    
    # 4. Giam chieu quan sat validation hien tai
    f_current <- matrix(
      (X_val[i, ] - mu_i) %*% Vd,
      nrow = 1
    )
    
    # 5. Tao du lieu huan luyen LSTM
    lstm_data <- create_lstm_data(
      F_window,
      Y_window,
      lag
    )
    
    # 6. Giai phong trang thai truoc khi tao model
    keras3::clear_session(free_memory = FALSE)
    
    # 7. Xay dung LSTM
    model <- build_lstm_model(
      n_features = d,
      lag = lag,
      learning_rate = learning_rate
    )
    
    # 8. Early stopping
    es <- callback_early_stopping(
      monitor = "loss",
      patience = patience,
      restore_best_weights = TRUE
    )
    
    # 9. Huan luyen LSTM
    history <- fit(
      model,
      x = lstm_data$X,
      y = lstm_data$Y,
      epochs = max_epochs,
      batch_size = batch_size,
      callbacks = list(es),
      verbose = 0
    )
    
    # 10. Ghi nhan so epochs
    loss_history <- history$metrics$loss
    
    if (is.null(loss_history)) {
      loss_history <- history$history$loss
    }
    
    if (is.null(loss_history)) {
      stop("Loss history not found.")
    }
    
    epochs_used[i] <- length(loss_history)
    
    # 11. Tao sequence du bao
    seq_forecast <- rbind(
      tail(F_window, lag),
      f_current
    )
    
    stopifnot(
      nrow(seq_forecast) == lag + 1,
      ncol(seq_forecast) == d
    )
    
    # 12. Du bao Y validation
    pred_val[i] <- forecast_lstm(
      model,
      seq_forecast
    )[1]
    
    if (!is.finite(pred_val[i])) {
      stop(paste("Invalid forecast at i =", i))
    }
    
    # 13. Giai phong bo nho
    rm(model, history, es, lstm_data)
    
    keras3::clear_session(free_memory = FALSE)
    
    if (i %% 10 == 0) {
      gc(verbose = FALSE)
    }
    
    # 14. Thoi gian thuc hien
    elapsed <- as.numeric(
      difftime(Sys.time(), start_time, units = "secs")
    )
    
    cat(
      "Forecast =", round(pred_val[i], 6),
      "| Epochs =", epochs_used[i],
      "| Time =", round(elapsed, 2), "seconds\n"
    )
    
  }  # KET THUC EXPANDING WINDOW LOOP
  
  ##########################################################
  # VALIDATION RMSE
  ##########################################################
  
  validation_rmse <- sqrt(
    mean((Y_val - pred_val)^2)
  )
  
  ##########################################################
  # RETURN RESULTS
  ##########################################################
  
  result <- list(
    ValidationRMSE = validation_rmse,
    Forecasts = pred_val,
    Actuals = Y_val,
    MeanEpochs = mean(epochs_used),
    EpochsUsed = epochs_used
  )
  
  cat("\n======================================\n")
  cat("VALIDATION COMPLETED\n")
  cat("Validation RMSE =", validation_rmse, "\n")
  cat("Mean Epochs =", mean(epochs_used), "\n")
  cat("======================================\n")
  
  return(result)
}


###########################################################  Validation TEST #####
# Skip when sourced from 04_GRID_SEARCH.R (sys.nframe() > 0).

if (sys.nframe() == 0L) {
  result <- validation_expanding_lstm(
    X_tr = X_tr,
    Y_tr = Y_tr,
    X_val = X_val,
    Y_val = Y_val,
    Vd = Vd,
    lag = 5,
    batch_size = 16,
    learning_rate = 0.001,
    max_epochs = 50,
    patience = 5
  )
}

