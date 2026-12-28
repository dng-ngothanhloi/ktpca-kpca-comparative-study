# Author: Loi Ngo Thanh
# Task:
#   Create run directories and write experiment artifacts: JSON metadata,
#   projected scores, summary tables, eigenvalues, and variance workbooks.
#
# Reads:  none. Callers pass in-memory objects and destination paths.
# Writes: artifacts/r_paperA/{run_id}/ and nested dataset/method folders:
#         eigenvalues.csv, eigenvalues_full.csv, variance.xlsx,
#         variance_full.xlsx, cer_to_d.json, kernel_meta.json,
#         projected_data.csv, PCA_result_*.xlsx,
#         KPCA_kernel_result_*.xlsx, KTPCA_kernel_result_*.xlsx,
#         intrinsic_metrics.json, intrinsic_DR_summary_*.csv,
#         rho2_metadata_*.json.

ensure_dir <- function(path) {
  if (!dir.exists(path)) dir.create(path, recursive = TRUE)
}

build_run_dir <- function(base_dir) {
  ts <- format(Sys.time(), "%Y%m%d_%H%M%S")
  dir <- file.path(base_dir, ts)
  suffix <- 0L
  while (dir.exists(dir)) {
    suffix <- suffix + 1L
    dir <- file.path(base_dir, sprintf("%s_%02d", ts, suffix))
  }
  ensure_dir(dir)
  dir
}

resolve_run_dir <- function(base_dir = OUTPUT_BASE_DIR) {
  dir <- NULL
  if (exists("RUN_DIR", envir = .GlobalEnv, inherits = FALSE)) {
    g <- get("RUN_DIR", envir = .GlobalEnv)
    if (is.character(g) && length(g) == 1L && nzchar(g)) dir <- g
  }
  if (is.null(dir)) {
    env_dir <- Sys.getenv("RUN_DIR", unset = "")
    if (nzchar(env_dir)) dir <- env_dir
  }
  if (!is.null(dir)) {
    ensure_dir(dir)
    return(dir)
  }
  build_run_dir(base_dir)
}

save_json <- function(data_list, path) {
  json_str <- jsonlite::toJSON(
    data_list, auto_unbox = TRUE, pretty = TRUE, na = "null", digits = 16
  )
  writeLines(json_str, path)
}

save_projected_csv <- function(Z_train, Z_test, y_train, y_test, path) {
  d <- ncol(Z_train)
  pc_names <- paste0("PC", seq_len(d))
  train_df <- data.frame(Set = "Training", y = y_train, Z_train)
  test_df <- data.frame(Set = "Testing", y = y_test, Z_test)
  colnames(train_df) <- c("Set", "y", pc_names)
  colnames(test_df) <- c("Set", "y", pc_names)
  write.csv(rbind(train_df, test_df), path, row.names = FALSE)
}

save_components_xlsx <- function(Z_train, Z_test, y_train, y_test, path) {
  d <- ncol(Z_train)
  pc_names <- paste0("PC", seq_len(d))
  train_df <- data.frame(Set = "Training", y = y_train, Z_train)
  test_df <- data.frame(Set = "Testing", y = y_test, Z_test)
  colnames(train_df) <- c("Set", "y", pc_names)
  colnames(test_df) <- c("Set", "y", pc_names)
  openxlsx::write.xlsx(rbind(train_df, test_df), path, overwrite = TRUE)
}

write_summary_csv <- function(summary_rows, path) {
  if (length(summary_rows) == 0) {
    cat("[WARNING] No summary rows to write\n")
    return(invisible(NULL))
  }
  df <- do.call(rbind, lapply(summary_rows, function(row) {
    as.data.frame(row, stringsAsFactors = FALSE)
  }))
  write.csv(df, path, row.names = FALSE)
}

save_eigenvalues_csv <- function(eigvals, path) {
  write(sprintf("%.18e", as.numeric(eigvals)), file = path)
}

save_variance_xlsx <- function(eigvals, path) {
  eigs <- as.numeric(eigvals)
  eig_sum <- sum(eigs)
  if (!is.finite(eig_sum) || eig_sum <= 0) eig_sum <- 1.0
  explained <- eigs / eig_sum
  df <- data.frame(
    component = seq_along(eigs),
    eigenvalue = eigs,
    explained_ratio = explained,
    cumulative_ratio = cumsum(explained),
    stringsAsFactors = FALSE
  )
  openxlsx::write.xlsx(df, path, overwrite = TRUE)
}

save_kernel_spectrum_artifacts <- function(out_dir, eigvals_stored, kernel_meta,
                                           cer_map, eigvals_full = NULL) {
  ensure_dir(out_dir)
  save_eigenvalues_csv(eigvals_stored, file.path(out_dir, "eigenvalues.csv"))
  save_variance_xlsx(eigvals_stored, file.path(out_dir, "variance.xlsx"))
  save_json(cer_map, file.path(out_dir, "cer_to_d.json"))
  save_json(kernel_meta, file.path(out_dir, "kernel_meta.json"))
  if (!is.null(eigvals_full) && length(eigvals_full) > 0) {
    save_eigenvalues_csv(eigvals_full, file.path(out_dir, "eigenvalues_full.csv"))
    save_variance_xlsx(eigvals_full, file.path(out_dir, "variance_full.xlsx"))
  }
}
