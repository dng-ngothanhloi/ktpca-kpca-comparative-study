# Author: Loi Ngo Thanh
# Task:
#   Load one configured dataset, take a prefix train/test split with no
#   shuffle, fit scaling on the train block only, and apply that fit to
#   train and test. KTPCA then column-centers the scaled matrices.
#
# Reads:  ds$path from config_dr.R, via load_dataset_table() in data/load.R.
#         Missing files are skipped; this module does not write artifacts.
# Writes: none.
#
#' Prefix split. Train-only fit of scaling. No shuffle.
temporal_split <- function(X, y, train_ratio = TRAIN_RATIO) {
  m <- nrow(X)
  train_size <- floor(train_ratio * m)
  if (train_size < 10) {
    stop("[temporal_split] Train size too small: ", train_size)
  }
  list(
    X_train = X[seq_len(train_size), , drop = FALSE],
    X_test = X[(train_size + 1):m, , drop = FALSE],
    y_train = y[seq_len(train_size)],
    y_test = y[(train_size + 1):m],
    train_size = as.integer(train_size),
    m = as.integer(m)
  )
}

#' Train-fit scaling applied to train and test.
scale_train_test <- function(X_train, X_test, scaling) {
  if (identical(scaling, "standard")) {
    train_center <- colMeans(X_train, na.rm = TRUE)
    train_sd <- apply(X_train, 2, sd, na.rm = TRUE)
    train_sd[train_sd == 0] <- 1
    return(list(
      X_train_scaled = scale(X_train, center = train_center, scale = train_sd),
      X_test_scaled = scale(X_test, center = train_center, scale = train_sd),
      scaling = scaling
    ))
  }
  if (identical(scaling, "mean_center")) {
    train_center <- colMeans(X_train, na.rm = TRUE)
    return(list(
      X_train_scaled = scale(X_train, center = train_center, scale = FALSE),
      X_test_scaled = scale(X_test, center = train_center, scale = FALSE),
      scaling = scaling
    ))
  }
  list(X_train_scaled = X_train, X_test_scaled = X_test, scaling = scaling)
}

#' Extra column-centering used by KTPCA after the dataset scaling step.
ktpca_column_center <- function(X_train_scaled, X_test_scaled) {
  X_c_train <- scale(X_train_scaled, center = TRUE, scale = FALSE)
  col_means <- attr(X_c_train, "scaled:center")
  X_c_test <- scale(X_test_scaled, center = col_means, scale = FALSE)
  list(X_c_train = X_c_train, X_c_test = X_c_test, col_means = col_means)
}

prepare_dataset <- function(ds) {
  if (!file.exists(ds$path)) {
    cat(sprintf("  [SKIP] File not found: %s\n", ds$path))
    return(NULL)
  }
  raw <- tryCatch(
    load_dataset_table(ds$path),
    error = function(e) {
      cat(sprintf("  [ERROR] Load failed: %s\n", e$message))
      NULL
    }
  )
  if (is.null(raw)) return(NULL)
  feat <- select_feature_matrix(raw, ds)
  spl <- tryCatch(
    temporal_split(feat$X, feat$y),
    error = function(e) {
      cat(sprintf("  [SKIP] %s\n", e$message))
      NULL
    }
  )
  if (is.null(spl)) return(NULL)
  sc <- scale_train_test(spl$X_train, spl$X_test, ds$scaling)
  list(
    id = ds$id,
    group = ds$group,
    scaling = ds$scaling,
    path = ds$path,
    target_col = ds$target_col,
    X_train_scaled = sc$X_train_scaled,
    X_test_scaled = sc$X_test_scaled,
    y_train = spl$y_train,
    y_test = spl$y_test,
    train_size = spl$train_size,
    m = spl$m,
    p = ncol(feat$X),
    feature_cols = feat$feature_cols
  )
}
