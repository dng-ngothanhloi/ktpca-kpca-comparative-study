# Author: Loi Ngo Thanh
# Task:
#   Run the Tier 1 PCA experiment on the configured datasets: load, split,
#   scale, fit PCA, select d by CER, compute intrinsic metrics, and write
#   the run artifacts. Loads the module tree if this file is the entry point.
#   Folder name may be r-src or src. Run from the project root (data/ lives there).
#
# Reads:  data/NEW_WAY/*.xlsx listed in config_dr.R (or benchmark RDS paths).
#         artifacts/subsample_indices/*.json when large-scale metrics reuse a cache.
# Writes: artifacts/r_paperA/{run_id}/intrinsic_DR_summary_pca.csv
#         artifacts/r_paperA/{run_id}/{dataset}/PCA/PCA/
#           eigenvalues.csv, variance.xlsx, kernel_meta.json, cer_to_d.json,
#           PCA_result_{dataset}.xlsx
#           cer_{tau}/projected_data.csv, cer_{tau}/intrinsic_metrics.json
#         artifacts/subsample_indices/*.json on first large-scale subsample.
if (!exists(".r_src_root", envir = .GlobalEnv, inherits = FALSE)) {
  local({
    args <- commandArgs(trailingOnly = FALSE)
    f <- sub("^--file=", "", grep("^--file=", args, value = TRUE))
    here <- NULL
    if (length(f) >= 1L) {
      p <- f[[1L]]
      if (!file.exists(p)) p <- file.path(getwd(), p)
      if (file.exists(p)) here <- dirname(normalizePath(p))
    }
    if (is.null(here) && sys.nframe() > 0L) {
      for (i in seq_len(sys.nframe())) {
        ofile <- sys.frame(i)$ofile
        if (!is.null(ofile) && file.exists(ofile)) {
          here <- dirname(normalizePath(ofile))
          break
        }
      }
    }
    if (is.null(here)) {
      stop("Cannot resolve experiment_pca.R. Run from the project root.")
    }
    loader <- file.path(dirname(here), "load_r_modules.R")
    if (!file.exists(loader)) {
      stop("Missing ", loader, ". Copy the full R tree, not this file alone.")
    }
    source(loader, local = FALSE)
  })
}

run_pca_experiment <- function(datasets = DATASETS, run_dir = resolve_run_dir()) {
  cat(sprintf("[PCA] Run directory: %s\n", run_dir))
  summary_rows <- list()

  for (ds in datasets) {
    cat(sprintf("\n══════════════════════════════════════════════════════════════\n"))
    cat(sprintf("[PCA] Dataset: %s | Group: %s | Scaling: %s\n", ds$id, ds$group, ds$scaling))
    prep <- prepare_dataset(ds)
    if (is.null(prep)) next
    cat(sprintf("[PCA] Loaded: %d obs × %d features\n", prep$m, prep$p))
    cat(sprintf("[PCA] Split: train=%d | test=%d\n", prep$train_size, prep$m - prep$train_size))
    cat(sprintf("[PCA] Scaling: %s\n", prep$scaling))

    out_dir <- file.path(run_dir, prep$id, "PCA", "PCA")
    tryCatch({
      m_train <- nrow(prep$X_train_scaled)
      packed <- fit_pca(prep$X_train_scaled, prep$X_test_scaled)
      eigvals_all <- packed$eigvals
      Z_train_full <- packed$Z_train
      Z_test_full <- packed$Z_test

      if (!any(eigvals_all > 0)) {
        cat(sprintf("  [SKIP] %s PCA: no positive eigenvalues\n", prep$id))
      } else {
        selected <- select_d_from_spectrum(
          eigvals_all, CER_LIST,
          eigvals_full = eigvals_all,
          trace_full = sum(eigvals_all)
        )
        cer_result <- selected$cer_result
        eigvals_pos <- cer_result$eigvals_pos
        cer_map <- selected$cer_map
        cer_at_tau <- selected$cer_at_tau
        d_max <- selected$d_max
        n_pos <- length(eigvals_pos)
        audit_fields <- spectrum_audit_fields(
          eigvals_all, "singular_value_squared", sum(eigvals_all)
        )
        kernel_meta <- c(
          list(
            method = "PCA",
            kernel_id = "none",
            kernel_family = "linear",
            kernel_short = "PCA",
            approximation = "exact",
            decomposition = "svd",
            score_convention = "X_c %*% V",
            eigenvalue_convention = "singular_value_squared",
            eigen_solver = "svd",
            intrinsic_scope = INTRINSIC_SCOPE,
            train_ratio = TRAIN_RATIO,
            m_train = m_train,
            scaling = prep$scaling,
            d_at_max_cer = d_max,
            n_variables = prep$p,
            d_over_n_limit = D_OVER_P_LIMIT,
            components_n_columns = d_max,
            cer_at_tau = cer_at_tau
          ),
          audit_fields
        )
        ensure_dir(out_dir)
        save_kernel_spectrum_artifacts(
          out_dir, eigvals_all, kernel_meta, cer_map,
          eigvals_full = eigvals_all
        )
        save_components_xlsx(
          Z_train_full[, seq_len(n_pos), drop = FALSE],
          Z_test_full[, seq_len(n_pos), drop = FALSE],
          prep$y_train, prep$y_test,
          file.path(out_dir, sprintf("PCA_result_%s.xlsx", prep$id))
        )
        for (tau in CER_LIST) {
          tau_info <- cer_at_tau[[tau_key(tau)]]
          d <- tau_info$d
          Z_train_d <- Z_train_full[, seq_len(d), drop = FALSE]
          Z_test_d <- Z_test_full[, seq_len(d), drop = FALSE]
          cer_dir <- file.path(out_dir, paste0("cer_", tau))
          ensure_dir(cer_dir)
          save_projected_csv(
            Z_train_d, Z_test_d, prep$y_train, prep$y_test,
            file.path(cer_dir, "projected_data.csv")
          )
          metrics <- resolve_intrinsic_metrics(
            prep$X_train_scaled, Z_train_d, intrinsic_cfg(prep$id)
          )
          metrics_out <- c(
            list(
              dataset = prep$id, method = "PCA", kernel = "none",
              kernel_short = "PCA", cer_threshold = tau, d = d,
              intrinsic_scope = INTRINSIC_SCOPE,
              train_ratio = TRAIN_RATIO,
              scaling = prep$scaling,
              n_variables = prep$p, m_train = prep$train_size,
              cer_actual_stored = tau_info$cer_actual_stored
            ),
            metrics
          )
          save_json(metrics_out, file.path(cer_dir, "intrinsic_metrics.json"))
          summary_rows[[length(summary_rows) + 1]] <- list(
            dataset = prep$id, method = "PCA", kernel = "PCA",
            cer = tau, n_components_keep = d,
            intrinsic_scope = INTRINSIC_SCOPE,
            n_samples_used = metrics$n_samples_used,
            n_variables = prep$p,
            d_over_n = round(d / prep$p, 4),
            mds_stress = metrics$mds_stress,
            rv_coefficient = metrics$rv_coefficient,
            spearman_dist_corr = metrics$spearman_dist_corr,
            pearson_dist_corr = metrics$pearson_dist_corr,
            trustworthiness = metrics$trustworthiness,
            large_scale_policy_applied = metrics$large_scale_policy_applied,
            n_eigen_stored = audit_fields$n_eigen_stored,
            stored_eigen_sum = audit_fields$stored_eigen_sum,
            cer_actual_stored = tau_info$cer_actual_stored,
            large_scale_approximation_method = metrics$large_scale_approximation_method,
            subsample_size_used = metrics$subsample_size_used,
            subsample_repeats = metrics$subsample_repeats,
            subsample_seeds = paste(metrics$subsample_seeds, collapse = ";")
          )
          cat(sprintf("  [%s] PCA CER=%.2f d=%d\n", prep$id, tau, d))
        }
      }
    }, error = function(e) {
      cat(sprintf("  [ERROR] %s PCA: %s\n", ds$id, e$message))
    })
  }

  write_summary_csv(summary_rows, file.path(run_dir, "intrinsic_DR_summary_pca.csv"))
  cat(sprintf("[PCA] DONE | Summary: %s\n", file.path(run_dir, "intrinsic_DR_summary_pca.csv")))
  invisible(run_dir)
}

if (!isTRUE(get0(".r_modules_loading", ifnotfound = FALSE)) &&
    exists("r_is_cli_entry", mode = "function") &&
    isTRUE(r_is_cli_entry("experiment_pca.R"))) {
  run_pca_experiment()
}
