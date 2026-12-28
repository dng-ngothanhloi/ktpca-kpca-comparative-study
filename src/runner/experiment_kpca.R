# Author: Loi Ngo Thanh
# Task:
#   Run the Tier 1 KPCA experiment on the configured datasets: load, split,
#   scale, estimate rho^2 on rows, fit each governed kernel, select d by CER,
#   compute intrinsic metrics, and write the run artifacts. Loads the module
#   tree if this file is the entry point.
#   Folder name may be r-src or src. Run from the project root (data/ lives there).
#
# Reads:  data/NEW_WAY/*.xlsx listed in config_dr.R (or benchmark RDS paths).
#         artifacts/subsample_indices/*.json when large-scale metrics reuse a cache.
# Writes: artifacts/r_paperA/{run_id}/intrinsic_DR_summary_kpca.csv
#         artifacts/r_paperA/{run_id}/rho2_metadata_kpca.json
#         artifacts/r_paperA/{run_id}/{dataset}/KPCA/{kernel}/
#           eigenvalues.csv, variance.xlsx, kernel_meta.json, cer_to_d.json,
#           eigenvalues_full.csv and variance_full.xlsx when the full audit is stored,
#           KPCA_kernel_result_{dataset}_{kernel}.xlsx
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
      stop("Cannot resolve experiment_kpca.R. Run from the project root.")
    }
    loader <- file.path(dirname(here), "load_r_modules.R")
    if (!file.exists(loader)) {
      stop("Missing ", loader, ". Copy the full R tree, not this file alone.")
    }
    source(loader, local = FALSE)
  })
}

run_kpca_experiment <- function(datasets = DATASETS, run_dir = resolve_run_dir()) {
  cat(sprintf("[KPCA] Run directory: %s\n", run_dir))
  summary_rows <- list()
  rho2_metadata <- list()

  for (ds in datasets) {
    cat(sprintf("\n══════════════════════════════════════════════════════════════\n"))
    cat(sprintf("[KPCA] Dataset: %s | Group: %s | Scaling: %s\n", ds$id, ds$group, ds$scaling))
    prep <- prepare_dataset(ds)
    if (is.null(prep)) next
    cat(sprintf("[KPCA] Loaded: %d obs × %d features\n", prep$m, prep$p))
    cat(sprintf("[KPCA] Split: train=%d | test=%d\n", prep$train_size, prep$m - prep$train_size))

    cat("[KPCA] Computing rho2 (1-NN squared distance, row space)...\n")
    rho2_raw <- rho2_1nn(prep$X_train_scaled)
    epsilon_floor_applied <- rho2_raw < EPSILON_FLOOR
    rho2_base <- max(rho2_raw, EPSILON_FLOOR)
    cat(sprintf("[KPCA] rho2_expected = %.6f | sigma_GA1 = %.6e\n",
                rho2_base, 1.0 / (2.0 * rho2_base)))
    rho2_metadata[[prep$id]] <- make_rho2_record(
      prep, "KPCA", rho2_raw, rho2_base, epsilon_floor_applied
    )

    kernels <- build_all_kernels(prep$group, rho2_base, EPSILON_FLOOR)
    cat(sprintf(
      "[KPCA] spectrum_policy=%s | bounded K_max=min(%d-1, %d)=%d | Kernels: %d\n",
      SPECTRUM_POLICY,
      nrow(prep$X_train_scaled), ncol(prep$X_train_scaled),
      kpca_component_count(nrow(prep$X_train_scaled), ncol(prep$X_train_scaled)),
      length(kernels)
    ))

    for (k_name in names(kernels)) {
      k <- kernels[[k_name]]
      out_kernel_dir <- file.path(run_dir, prep$id, "KPCA", k$short)
      tryCatch({
        packed <- NULL; scores <- NULL; knc <- NULL
        Z_train_full <- NULL; Z_test_full <- NULL
        m_train <- nrow(prep$X_train_scaled)
        packed <- fit_kpca_kernel_eigen(prep$X_train_scaled, k$kernel_obj)
        K_max <- kpca_component_count(
          m_train, ncol(prep$X_train_scaled), length(packed$eig$values)
        )
        if (packed$eig$values[K_max] < 1e-4) {
          warning("eigenvalues of the kernel matrix are below threshold!")
        }
        proj <- project_kpca(
          packed, prep$X_train_scaled, prep$X_test_scaled, k$kernel_obj, K_max
        )
        Z_train_full <- proj$Z_train
        Z_test_full <- proj$Z_test
        eigvals_stored <- proj$eigvals_stored
        packed <- NULL

        if (!any(eigvals_stored > 0)) {
          cat(sprintf("  [SKIP] %s %s: no positive eigenvalues\n", prep$id, k$short))
        } else {
          audit <- kpca_full_spectrum_audit(prep$X_train_scaled, k$kernel_obj, m_train)
          selected <- select_d_from_spectrum(
            eigvals_stored, CER_LIST,
            eigvals_full = audit$eigvals_full,
            trace_full = audit$trace_centered_kernel
          )
          cer_result <- selected$cer_result
          eigvals_pos <- cer_result$eigvals_pos
          cer_map <- selected$cer_map
          cer_at_tau <- selected$cer_at_tau
          audit_fields <- spectrum_audit_fields(
            eigvals_stored, "centered_kernel", audit$trace_centered_kernel
          )
          d_max <- selected$d_max
          gamma_val <- poly_gamma(prep$group, k_name, k)
          kernel_meta <- c(
            list(
              method = "KPCA",
              kernel_id = k_name,
              kernel_family = k$family,
              kernel_short = k$short,
              rho2_expected = rho2_base,
              rho2_raw = rho2_raw,
              gamma = gamma_val,
              approximation = "exact",
              kernel_center = NA,
              spectrum_policy = SPECTRUM_POLICY,
              K_max = K_max,
              approximation_method = "exact_dense",
              eigen_solver = EIGEN_SOLVER,
              rho2_estimator = RHO2_ESTIMATOR,
              epsilon_floor_applied = epsilon_floor_applied,
              landmarks = NA,
              trace_centered_kernel = audit$trace_centered_kernel,
              full_spectrum_audit = audit$full_spectrum_audit,
              n_eigen_full = if (!is.null(audit$eigvals_full)) length(audit$eigvals_full) else NA,
              intrinsic_scope = INTRINSIC_SCOPE,
              train_ratio = TRAIN_RATIO,
              m_train = m_train,
              scaling = prep$scaling,
              d_at_max_cer = d_max,
              n_variables = prep$p,
              d_over_n_limit = D_OVER_P_LIMIT,
              components_excel = "columns_to_max_cer",
              components_n_columns = d_max,
              cer_at_tau = cer_at_tau
            ),
            audit_fields
          )
          ensure_dir(out_kernel_dir)
          save_kernel_spectrum_artifacts(
            out_kernel_dir, eigvals_stored, kernel_meta, cer_map,
            eigvals_full = audit$eigvals_full
          )
          n_pos <- length(eigvals_pos)
          save_components_xlsx(
            Z_train_full[, 1:n_pos, drop = FALSE],
            Z_test_full[, 1:n_pos, drop = FALSE],
            prep$y_train, prep$y_test,
            file.path(out_kernel_dir, sprintf("KPCA_kernel_result_%s_%s.xlsx", prep$id, k$short))
          )
          for (tau in CER_LIST) {
            tau_info <- cer_at_tau[[tau_key(tau)]]
            d <- tau_info$d
            Z_train_d <- Z_train_full[, 1:d, drop = FALSE]
            Z_test_d <- Z_test_full[, 1:d, drop = FALSE]
            cer_dir <- file.path(out_kernel_dir, paste0("cer_", tau))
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
                dataset = prep$id, method = "KPCA", kernel = k_name,
                kernel_short = k$short, cer_threshold = tau, d = d,
                K_max = K_max, rho2 = rho2_base,
                sigma = if (k$family == "rbf") k$sigma else NA,
                gamma = gamma_val,
                intrinsic_scope = INTRINSIC_SCOPE,
                train_ratio = TRAIN_RATIO,
                scaling = prep$scaling,
                n_variables = prep$p, m_train = prep$train_size,
                approximation_mode = "",
                spectrum_policy = SPECTRUM_POLICY,
                approximation_method = "exact_dense",
                eigen_solver = EIGEN_SOLVER,
                n_eigen_stored = audit_fields$n_eigen_stored,
                stored_eigen_sum = audit_fields$stored_eigen_sum,
                kernel_trace_coverage = audit_fields$kernel_trace_coverage,
                cer_actual_stored = tau_info$cer_actual_stored,
                cer_actual_full_positive = tau_info$cer_actual_full_positive,
                cer_actual_full_trace = tau_info$cer_actual_full_trace
              ),
              metrics
            )
            save_json(metrics_out, file.path(cer_dir, "intrinsic_metrics.json"))
            summary_rows[[length(summary_rows) + 1]] <- list(
              dataset = prep$id, method = "KPCA", kernel = k$short,
              cer = tau, n_components_keep = d,
              intrinsic_scope = INTRINSIC_SCOPE,
              n_samples_used = metrics$n_samples_used,
              n_variables = prep$p,
              d_over_n = round(d / prep$p, 4),
              compression_ratio = round(d / prep$p, 4),
              mds_stress = metrics$mds_stress,
              rv_coefficient = metrics$rv_coefficient,
              spearman_dist_corr = metrics$spearman_dist_corr,
              pearson_dist_corr = metrics$pearson_dist_corr,
              trustworthiness = metrics$trustworthiness,
              large_scale_policy_applied = metrics$large_scale_policy_applied,
              approximation_mode = "",
              spectrum_policy = SPECTRUM_POLICY,
              K_max = K_max,
              approximation_method = "exact_dense",
              n_eigen_stored = audit_fields$n_eigen_stored,
              stored_eigen_sum = audit_fields$stored_eigen_sum,
              cer_actual_stored = tau_info$cer_actual_stored,
              cer_actual_full_positive = tau_info$cer_actual_full_positive,
              cer_actual_full_trace = tau_info$cer_actual_full_trace,
              large_scale_approximation_method = metrics$large_scale_approximation_method,
              subsample_size_used = metrics$subsample_size_used,
              subsample_repeats = metrics$subsample_repeats,
              subsample_seeds = paste(metrics$subsample_seeds, collapse = ";")
            )
            cat(sprintf("  [%s] KPCA %s CER=%.2f d=%d ✓\n", prep$id, k$short, tau, d))
          }
        }
      }, error = function(e) {
        cat(sprintf("  [ERROR] %s KPCA %s: %s\n", prep$id, k_name, e$message))
      })
    }
  }

  write_summary_csv(summary_rows, file.path(run_dir, "intrinsic_DR_summary_kpca.csv"))
  save_json(rho2_metadata, file.path(run_dir, "rho2_metadata_kpca.json"))
  cat(sprintf("[KPCA] DONE | Summary: %s\n", file.path(run_dir, "intrinsic_DR_summary_kpca.csv")))
  invisible(run_dir)
}

if (!isTRUE(get0(".r_modules_loading", ifnotfound = FALSE)) &&
    exists("r_is_cli_entry", mode = "function") &&
    isTRUE(r_is_cli_entry("experiment_kpca.R"))) {
  run_kpca_experiment()
}
