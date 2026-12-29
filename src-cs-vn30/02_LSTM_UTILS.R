# Author: Thanh Do Van
# Maintainer: Loi Ngo Thanh
# Date: 2026-12-28
# Description: This script is used to create the LSTM data for the VN30 dataset.
############################################################
# PART 2
# LSTM UTILITY FUNCTIONS
############################################################

if (!exists("CS_CONFIG_LOCKED") || !isTRUE(CS_CONFIG_LOCKED)) {
  src_cs <- local({
    args <- commandArgs(trailingOnly = FALSE)
    f <- grep("^--file=", args, value = TRUE)
    if (length(f)) {
      d <- dirname(normalizePath(sub("^--file=", "", f[[1]])))
      if (file.exists(file.path(d, "config_cs.R"))) return(d)
    }
    if (file.exists("src-cs-vn30/config_cs.R")) return(normalizePath("src-cs-vn30"))
    if (file.exists("config_cs.R")) return(normalizePath("."))
    stop("Cannot locate src-cs-vn30/config_cs.R")
  })
  source(file.path(src_cs, "config_cs.R"), local = FALSE)
}

library(keras3)
library(tensorflow)

############################################################
# FUNCTION 1
# CREATE LSTM DATA
############################################################
#
# Ý tưởng:
#
# lag = 6
#
# (F[t-8],...,F[t])
# ---->
# Y[t]
#
############################################################

create_lstm_data <- function(F, Y, lag) {
  
  F <- as.matrix(F)
  Y <- as.numeric(Y)
  
  n <- nrow(F)
  d <- ncol(F)
  
  if (n <= lag) {
    stop("Number of observations must be greater than lag.")
  }
  
  if (length(Y) != n) {
    stop("Number of observations in F and Y do not match.")
  }
  
  n_samples <- n - lag
  
  X_array <- array(
    0,
    dim = c(n_samples, lag + 1, d)
  )
  
  Y_array <- numeric(n_samples)
  
  for (j in seq_len(n_samples)) {
    
    t <- j + lag
    
    X_array[j, , ] <-
      F[(t-lag):t, , drop = FALSE]
    
    Y_array[j] <- Y[t]
  }
  
  return(
    list(
      X = X_array,
      Y = Y_array
    )
  )
}


############################################################
# FUNCTION 2
# BUILD LSTM MODEL
############################################################

build_lstm_model <- function(
    n_features,
    lag,
    learning_rate = 0.001
){
  
  model <- keras_model_sequential(
    layers = list(
      
      layer_input(
        shape = c(
          lag + 1,
          n_features
        )
      ),
      
      layer_lstm(
        units = n_features
      ),
      
      layer_dense(
        units = 2,
        activation = "relu"
      ),
      
      layer_dense(
        units = 1
      )
      
    )
  )
  
  compile(
    model,
    optimizer = optimizer_adam(
      learning_rate = learning_rate
    ),
    loss = "mse"
  )
  
  model
}

############################################################
# FUNCTION 3
# EARLY STOPPING

############################################################
get_early_stopping <- function(
    patience = 10
){
  
  callback_early_stopping(
    monitor = "loss",
    patience = patience,
    restore_best_weights = TRUE
  )
  
}


############################################################
# FUNCTION 4
# TRAIN MODEL
############################################################
train_lstm_model <- function(
    model,
    lstm_data,
    batch_size = 16,
    epochs = 200,
    patience = 10
){
  
  es <- get_early_stopping(
    patience
  )
  
  history <- fit(
    model,
    
    x = lstm_data$X,
    
    y = lstm_data$Y,
    
    epochs = epochs,
    
    batch_size = batch_size,
    
    callbacks = list(es),
    
    verbose = 0
  )
  
  history
}

############################################################
# FUNCTION 5
# FORECAST
############################################################

forecast_lstm <- function(
    model,
    sequence_matrix
){
  
  d <- ncol(sequence_matrix)
  
  lag_plus_one <- nrow(
    sequence_matrix
  )
  
  x <- array(
    as.numeric(sequence_matrix),
    dim = c(
      1,
      lag_plus_one,
      d
    )
  )
  
  pred <- predict(
    model,
    x,
    verbose = 0
  )
  
  as.numeric(pred)
}

############################################################
# FUNCTION 6
# SAVE / LOAD TEST LSTM MODELS
############################################################

save_lstm_model <- function(model, path) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  keras3::save_model(model, path, overwrite = TRUE)
  if (!file.exists(path)) stop("Cannot save LSTM model: ", path)
  invisible(path)
}

load_lstm_model <- function(path) {
  if (!file.exists(path)) stop("Missing LSTM model: ", path)
  keras3::load_model(path, compile = FALSE)
}
