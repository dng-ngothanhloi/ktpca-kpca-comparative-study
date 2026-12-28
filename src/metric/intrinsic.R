# Author: Loi Ngo Thanh
# Task:
#   Compute intrinsic DR metrics on the train prefix: MDS stress, RV
#   coefficient, Spearman and Pearson distance correlation, and
#   trustworthiness. Large datasets use a cached random subsample.
#
# Reads:  artifacts/subsample_indices/{dataset}_n{n}_size{size}_seed{seed}.json
#         when that file already exists.
# Writes: the same JSON index file when a large-scale subsample is drawn
#         for the first time.

compute_mds_stress <- function(X, Z) {
  dX <- as.vector(dist(X, method = "euclidean"))
  dZ <- as.vector(dist(Z, method = "euclidean"))
  norm_dX <- sqrt(sum(dX^2))
  if (norm_dX == 0) return(NaN)
  norm_dZ_sq <- sum(dZ^2)
  if (norm_dZ_sq == 0) return(1.0)
  alpha <- sum(dX * dZ) / norm_dZ_sq
  stress <- sqrt(sum((dX - alpha * dZ)^2)) / norm_dX
  max(0.0, min(1.0, stress))
}

compute_rv_coefficient <- function(X, Z) {
  Sx <- X %*% t(X)
  Sz <- Z %*% t(Z)
  num <- sum(Sx * Sz)
  denom <- sqrt(sum(Sx * Sx) * sum(Sz * Sz))
  if (denom == 0) return(NaN)
  num / denom
}

compute_spearman_dist <- function(X, Z) {
  dX <- as.vector(dist(X, method = "euclidean"))
  dZ <- as.vector(dist(Z, method = "euclidean"))
  if (length(dX) < 3) return(NaN)
  cor(dX, dZ, method = "spearman")
}

compute_pearson_dist <- function(X, Z) {
  dX <- as.vector(dist(X, method = "euclidean"))
  dZ <- as.vector(dist(Z, method = "euclidean"))
  if (length(dX) < 3) return(NaN)
  cor(dX, dZ, method = "pearson")
}

compute_trustworthiness <- function(X, Z, k = 5) {
  n <- nrow(X)
  if (n < k + 2) {
    k <- max(1, n - 2)
  }
  D_X <- as.matrix(dist(X, method = "euclidean"))
  D_Z <- as.matrix(dist(Z, method = "euclidean"))
  rank_X <- t(apply(D_X, 1, rank, ties.method = "first")) - 1
  rank_Z <- t(apply(D_Z, 1, rank, ties.method = "first")) - 1
  penalty <- 0
  for (i in seq_len(n)) {
    nn_Z <- which(rank_Z[i, ] > 0 & rank_Z[i, ] <= k)
    nn_X <- which(rank_X[i, ] > 0 & rank_X[i, ] <= k)
    U_k <- setdiff(nn_Z, nn_X)
    if (length(U_k) > 0) {
      penalty <- penalty + sum(rank_X[i, U_k] - k)
    }
  }
  denom <- n * k * (2 * n - 3 * k - 1)
  if (denom == 0) return(NaN)
  1 - (2 / denom) * penalty
}

compute_intrinsic_metrics <- function(X_ref, Z_d, cfg) {
  X_ref <- as.matrix(X_ref)
  Z_d <- as.matrix(Z_d)
  n <- nrow(X_ref)
  large_scale <- n > cfg$LARGE_SCALE_THRESH
  n_samples_used <- n
  seeds <- cfg$SUBSAMPLE_SEEDS
  if (is.null(seeds)) seeds <- cfg$SUBSAMPLE_SEED
  repeats <- cfg$SUBSAMPLE_REPEATS
  if (is.null(repeats)) repeats <- 1L
  seeds <- seeds[seq_len(min(repeats, length(seeds)))]

  if (large_scale) {
    mds_vals <- numeric(0); rv_vals <- numeric(0)
    sp_vals <- numeric(0); pe_vals <- numeric(0)
    for (sd in seeds) {
      ds_id <- if (!is.null(cfg$DATASET_ID)) cfg$DATASET_ID else "unknown"
      subsample_size <- min(cfg$SUBSAMPLE_SIZE, n)
      idx_key <- sprintf("%s_n%d_size%d_seed%d", ds_id, n, subsample_size, sd)
      idx_dir <- file.path("artifacts", "subsample_indices")
      idx_path <- file.path(idx_dir, paste0(idx_key, ".json"))
      if (file.exists(idx_path)) {
        idx_0based <- jsonlite::fromJSON(idx_path)
        idx <- idx_0based + 1L
      } else {
        ensure_dir(idx_dir)
        set.seed(sd)
        idx <- sample(n, subsample_size)
        jsonlite::write_json(as.integer(idx - 1L), idx_path, auto_unbox = FALSE)
      }
      X_sub <- X_ref[idx, , drop = FALSE]
      Z_sub <- Z_d[idx, , drop = FALSE]
      mds_vals <- c(mds_vals, tryCatch(compute_mds_stress(X_sub, Z_sub), error = function(e) NaN))
      rv_vals <- c(rv_vals, tryCatch(compute_rv_coefficient(X_sub, Z_sub), error = function(e) NaN))
      sp_vals <- c(sp_vals, tryCatch(compute_spearman_dist(X_sub, Z_sub), error = function(e) NaN))
      pe_vals <- c(pe_vals, tryCatch(compute_pearson_dist(X_sub, Z_sub), error = function(e) NaN))
    }
    mds <- mean(mds_vals, na.rm = TRUE)
    rv <- mean(rv_vals, na.rm = TRUE)
    sp <- mean(sp_vals, na.rm = TRUE)
    pe <- mean(pe_vals, na.rm = TRUE)
    large_scale_approx_method <- paste0("subsample_", cfg$SUBSAMPLE_SIZE)
    subsample_size_used <- cfg$SUBSAMPLE_SIZE
    subsample_repeats <- length(seeds)
    subsample_seeds <- seeds
  } else {
    mds <- tryCatch(compute_mds_stress(X_ref, Z_d), error = function(e) NaN)
    rv <- tryCatch(compute_rv_coefficient(X_ref, Z_d), error = function(e) NaN)
    sp <- tryCatch(compute_spearman_dist(X_ref, Z_d), error = function(e) NaN)
    pe <- tryCatch(compute_pearson_dist(X_ref, Z_d), error = function(e) NaN)
    large_scale_approx_method <- "exact"
    subsample_size_used <- NA
    subsample_repeats <- NA
    subsample_seeds <- NA
  }

  trust <- tryCatch(
    compute_trustworthiness(X_ref, Z_d, k = cfg$TRUST_K),
    error = function(e) NaN
  )
  list(
    mds_stress = mds,
    rv_coefficient = rv,
    spearman_dist_corr = sp,
    pearson_dist_corr = pe,
    trustworthiness = trust,
    large_scale_policy_applied = large_scale,
    n_samples_used = n_samples_used,
    large_scale_approximation_method = large_scale_approx_method,
    subsample_size_used = subsample_size_used,
    subsample_repeats = subsample_repeats,
    subsample_seeds = subsample_seeds
  )
}

resolve_intrinsic_metrics <- function(X_ref, Z_d, cfg) {
  enabled <- get0("RUN_INTRINSIC_METRICS", envir = .GlobalEnv, ifnotfound = TRUE)
  if (isTRUE(enabled)) {
    return(compute_intrinsic_metrics(X_ref, Z_d, cfg))
  }
  list(
    mds_stress = NA_real_,
    rv_coefficient = NA_real_,
    spearman_dist_corr = NA_real_,
    pearson_dist_corr = NA_real_,
    trustworthiness = NA_real_,
    large_scale_policy_applied = FALSE,
    n_samples_used = nrow(X_ref),
    large_scale_approximation_method = "skipped",
    subsample_size_used = NA_real_,
    subsample_repeats = NA_real_,
    subsample_seeds = NA_real_
  )
}

intrinsic_cfg <- function(dataset_id) {
  list(
    LARGE_SCALE_THRESH = LARGE_SCALE_THRESH,
    SUBSAMPLE_SIZE = SUBSAMPLE_SIZE,
    SUBSAMPLE_SEEDS = SUBSAMPLE_SEEDS,
    SUBSAMPLE_REPEATS = SUBSAMPLE_REPEATS,
    TRUST_K = TRUST_K,
    DATASET_ID = dataset_id
  )
}
