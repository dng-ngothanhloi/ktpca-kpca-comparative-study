# Author: Loi Ngo Thanh
# =============================================================================
# PerformanceBenchmark_HamNhan.R
# Runtime and peak-memory benchmark for PCA, KPCA, and KTPCA.
#
# Task:
#   Build benchmark matrices, call the existing PCA / KPCA / KTPCA runners,
#   record SVD or kernel-eigen runtime and peak memory, and compare PL1
#   scores with PCA.
#
# Run from the project root:
#   source("src/PerformanceBenchmark_HamNhan.R")
#   BENCH_DATA_SOURCE <- "random"   # or "set10"
#   cases <- create_benchmark_matrices()
#   benchmark_pca()
#   benchmark_kpca()
#   benchmark_ktpca()
#   compare_pca_kpca_ktpca()
#
# Sourcing this file only defines the functions. The row grids at
# m = 5000, 7000, 9000 and the feature grids at l = 64, 89, 115 are large:
# KPCA eigen is O(m^3) and KTPCA eigen is O(p^3). Call the benchmark
# functions explicitly. Each call uses the current runners
# (experiment_pca.R, experiment_kpca.R, experiment_ktpca.R), CER 0.95,
# kernels PL1 and GA1, and turns intrinsic metrics off.
#
# Matrices are saved as uncompressed RDS. The pipelines read that format
# directly, so the benchmark does not rewrite them as csv.
#
# Reads:  data/NEW_WAY/SC.xlsx when BENCH_DATA_SOURCE = "set10"
#         artifacts/benchmark_hamnhan/matrices/manifest.rds
#         artifacts/benchmark_hamnhan/matrices_random/manifest.rds
#         artifacts/benchmark_hamnhan/runs/{dataset}/{pca,kpca,ktpca}/
#           intrinsic_DR_summary_*.csv
#           {dataset}/{PCA|KPCA|KTPCA}/.../cer_0.95/projected_data.csv
#           {dataset}/{PCA|KPCA|KTPCA}/.../eigenvalues.csv
# Writes: artifacts/benchmark_hamnhan/matrices/*.rds
#         artifacts/benchmark_hamnhan/matrices/manifest.rds
#         artifacts/benchmark_hamnhan/matrices/manifest.csv
#         artifacts/benchmark_hamnhan/matrices_random/*.rds
#         artifacts/benchmark_hamnhan/matrices_random/manifest.rds
#         artifacts/benchmark_hamnhan/matrices_random/manifest.csv
#         artifacts/benchmark_hamnhan/runs/{dataset}/{pca,kpca,ktpca}/...
#         artifacts/benchmark_hamnhan/benchmark_stages_{pca,kpca,ktpca}.csv
#         artifacts/benchmark_hamnhan/compare_pl1_pca_kpca_ktpca.csv
# =============================================================================

# "random" : N(0,1) matrices. Volumes:
#            5000x100, 7000x100, 9000x100, 500x5000, 500x7000, 500x9000
# "set10"  : matrices cut from data/NEW_WAY/SC.xlsx (critical_temp + 81 features)
# The benchmark runs on random matrices unless BENCH_DATA_SOURCE is set to "set10"
# before create_benchmark_matrices() or compare_pca_kpca_ktpca().
if (!exists("BENCH_DATA_SOURCE", envir = .GlobalEnv, inherits = FALSE)) {
  BENCH_DATA_SOURCE <- "random"
}
SET10_PATH <- "data/NEW_WAY/SC.xlsx"
BENCH_ROOT <- "artifacts/benchmark_hamnhan"
BENCH_SEED <- 20261208
RANDOM_SEED <- 123L
RANDOM_CASES <- data.frame(
  m_sample = c(5000L, 7000L, 9000L, 500L, 500L, 500L),
  n_features = c(100L, 100L, 100L, 5000L, 7000L, 9000L),
  stringsAsFactors = FALSE
)
ROW_CASES <- c(5000L, 7000L, 9000L)
FEATURE_L <- c(64L, 89L, 115L)
FEATURE_M <- 500L
COEF_MIN <- 0.75
COEF_MAX <- 1.25
BENCH_KERNELS <- c("PL1", "GA1")

# SC.xlsx has 82 columns: critical_temp and 81 numeric features, and no date
# column. Replicating those 81 columns l times gives
# 81*64 = 5184, 81*89 = 7209, 81*115 = 9315.
# The counts 5200/7280/9360 and 5056/7031/9085 do not divide the 81
# feature names evenly, so the matrices use the real feature block.

bench_src_root <- function() {
  if (exists(".r_src_root", envir = .GlobalEnv, inherits = FALSE)) {
    root <- get(".r_src_root", envir = .GlobalEnv)
    if (is.character(root) && length(root) == 1L &&
        file.exists(file.path(root, "config_dr.R")) &&
        file.exists(file.path(root, "load_r_modules.R"))) {
      return(normalizePath(root, winslash = "/"))
    }
  }
  candidates <- character()
  if (sys.nframe() > 0L) {
    for (i in seq_len(sys.nframe())) {
      ofile <- sys.frame(i)$ofile
      if (!is.null(ofile) && nzchar(ofile)) candidates <- c(candidates, ofile)
    }
  }
  args <- commandArgs(trailingOnly = FALSE)
  file_arg <- sub("^--file=", "", grep("^--file=", args, value = TRUE))
  if (length(file_arg)) candidates <- c(candidates, file_arg)
  for (p in candidates) {
    cand <- p
    if (!file.exists(cand)) cand <- file.path(getwd(), p)
    if (!file.exists(cand)) next
    d <- dirname(normalizePath(cand, winslash = "/"))
    for (step in seq_len(6L)) {
      if (file.exists(file.path(d, "config_dr.R")) &&
          file.exists(file.path(d, "load_r_modules.R"))) {
        return(normalizePath(d, winslash = "/"))
      }
      parent <- dirname(d)
      if (identical(parent, d)) break
      d <- parent
    }
  }
  for (p in c(file.path(getwd(), "src"), file.path(getwd(), "r-src"), getwd())) {
    if (file.exists(file.path(p, "config_dr.R")) &&
        file.exists(file.path(p, "load_r_modules.R"))) {
      return(normalizePath(p, winslash = "/"))
    }
  }
  stop(
    "Cannot locate the R source tree. Run from the project root ",
    "(the directory that contains data/)."
  )
}

ensure_bench_config <- function() {
  root <- bench_src_root()
  ready <- exists("run_pca_experiment", mode = "function") &&
    exists("run_kpca_experiment", mode = "function") &&
    exists("run_ktpca_experiment", mode = "function") &&
    exists("load_dataset_table", mode = "function") &&
    exists("build_run_dir", mode = "function") &&
    exists("POLY_RULES", envir = .GlobalEnv, inherits = FALSE) &&
    exists("DATE_COL_NAMES", envir = .GlobalEnv, inherits = FALSE)
  if (!ready) {
    locked <- isTRUE(get0("DR_CONFIG_LOCKED", envir = .GlobalEnv, ifnotfound = FALSE))
    if (locked && !exists("POLY_RULES", envir = .GlobalEnv, inherits = FALSE)) {
      assign("DR_CONFIG_LOCKED", FALSE, envir = .GlobalEnv)
      on.exit(assign("DR_CONFIG_LOCKED", TRUE, envir = .GlobalEnv), add = TRUE)
    }
    source(file.path(root, "load_r_modules.R"), local = FALSE)
  }
  if (!exists("DATE_COL_NAMES", envir = .GlobalEnv, inherits = FALSE)) {
    stop("config_dr.R did not define DATE_COL_NAMES.")
  }
  invisible(root)
}

read_set10_table <- function() {
  ensure_bench_config()
  if (!file.exists(SET10_PATH)) stop("Missing ", SET10_PATH)
  raw <- load_dataset_table(SET10_PATH)
  if (!("critical_temp" %in% names(raw))) {
    stop("SET10 table has no critical_temp column.")
  }
  raw
}

set10_feature_names <- function(raw) {
  setdiff(names(raw), c("critical_temp", DATE_COL_NAMES))
}

set10_keep_columns <- function(raw, feat_names) {
  unique(c(intersect(names(raw), DATE_COL_NAMES), "critical_temp", feat_names))
}

write_bench_rds <- function(frame, file_name) {
  dir_path <- file.path(BENCH_ROOT, "matrices")
  if (!dir.exists(dir_path)) dir.create(dir_path, recursive = TRUE)
  path <- file.path(dir_path, file_name)
  saveRDS(frame, path, compress = FALSE)
  path
}

dataset_entry <- function(id, path, m_sample, n_features, scenario, feature_copies = NA_integer_) {
  list(
    id = id,
    path = path,
    group = "B",
    target_col = "critical_temp",
    # Same protocol as SET10_SC in config_dr.R and the 20261121 run:
    # subtract the train column mean, do not divide by the standard deviation.
    scaling = "mean_center",
    m_sample = as.integer(m_sample),
    n_features = as.integer(n_features),
    scenario = scenario,
    feature_copies = as.integer(feature_copies)
  )
}

#' Build the six SET10 matrices and save them as RDS.
#'
#' Row grid: first 5000, 7000, and 9000 rows, all 81 features.
#' Feature grid: first 500 rows. Date and critical_temp stay as they are.
#' Each of the 81 feature columns is repeated l times, l in {64, 89, 115},
#' and each new column is the original column times one Uniform(0.75, 1.25)
#' draw. Headers are name_1, name_2, ... in feature-block order.
# RDS files store the raw numbers. Scaling is applied by the pipeline,
# so a manifest saved before the mean_center switch must not keep "standard".
refresh_case_scaling <- function(cases) {
  lapply(cases, function(case) {
    case$scaling <- "mean_center"
    case
  })
}

create_set10_benchmark_matrices <- function(force = FALSE) {
  manifest_path <- file.path(BENCH_ROOT, "matrices", "manifest.rds")
  if (!force && file.exists(manifest_path)) {
    cases <- refresh_case_scaling(readRDS(manifest_path))
    saveRDS(cases, manifest_path, compress = FALSE)
    return(cases)
  }
  raw <- read_set10_table()
  feat_names <- set10_feature_names(raw)
  if (length(feat_names) != 81L) {
    stop(sprintf("Expected 81 feature columns, found %d.", length(feat_names)))
  }

  cases <- list()
  for (m_sample in ROW_CASES) {
    if (nrow(raw) < m_sample) {
      stop(sprintf("SET10 has %d rows, cannot take %d.", nrow(raw), m_sample))
    }
    slice <- raw[seq_len(m_sample), set10_keep_columns(raw, feat_names), drop = FALSE]
    id <- sprintf("SET10_m%d_p%d", m_sample, length(feat_names))
    path <- write_bench_rds(slice, paste0(id, ".rds"))
    cases[[length(cases) + 1L]] <- dataset_entry(
      id, path, m_sample, length(feat_names), "rows"
    )
    cat(sprintf("[BENCH] Wrote %s (%d x %d features)\n", path, m_sample, length(feat_names)))
  }

  base_n <- FEATURE_M
  base <- raw[seq_len(base_n), feat_names, drop = FALSE]
  base_mat <- as.matrix(base)
  storage.mode(base_mat) <- "double"
  set.seed(BENCH_SEED)
  for (copies in FEATURE_L) {
    coef <- runif(length(feat_names) * copies, COEF_MIN, COEF_MAX)
    wide <- base_mat[, rep(seq_len(ncol(base_mat)), copies), drop = FALSE]
    wide <- sweep(wide, 2, coef, "*")
    colnames(wide) <- paste0(
      rep(feat_names, copies),
      "_",
      rep(seq_len(copies), each = length(feat_names))
    )
    frame <- data.frame(
      critical_temp = raw$critical_temp[seq_len(base_n)],
      wide,
      check.names = FALSE,
      stringsAsFactors = FALSE
    )
    date_cols <- intersect(names(raw), DATE_COL_NAMES)
    if (length(date_cols) >= 1L) {
      frame <- data.frame(
        setNames(list(raw[[date_cols[[1L]]]][seq_len(base_n)]), date_cols[[1L]]),
        frame,
        check.names = FALSE,
        stringsAsFactors = FALSE
      )
    }
    n_features <- ncol(wide)
    id <- sprintf("SET10_m%d_p%d_l%d", base_n, n_features, copies)
    path <- write_bench_rds(frame, paste0(id, ".rds"))
    cases[[length(cases) + 1L]] <- dataset_entry(
      id, path, base_n, n_features, "features", copies
    )
    cat(sprintf(
      "[BENCH] Wrote %s (%d x %d features, l=%d)\n",
      path, base_n, n_features, copies
    ))
  }

  saveRDS(cases, manifest_path, compress = FALSE)
  manifest_csv <- do.call(rbind, lapply(cases, function(case) {
    data.frame(
      id = case$id,
      scenario = case$scenario,
      m_sample = case$m_sample,
      n_features = case$n_features,
      feature_copies = case$feature_copies,
      path = case$path,
      stringsAsFactors = FALSE
    )
  }))
  write.csv(
    manifest_csv,
    file.path(BENCH_ROOT, "matrices", "manifest.csv"),
    row.names = FALSE
  )
  cases
}

#' N(0,1) matrix: rnorm(m * n), seeded by RANDOM_SEED, m, and p.
make_random_matrix <- function(m_sample, n_features, seed = RANDOM_SEED) {
  set.seed(seed + m_sample + n_features)
  matrix(rnorm(m_sample * n_features), nrow = m_sample, ncol = n_features)
}

#' One random case as an RDS the runners can read.
#' Date and critical_temp are attached so the loader has a target to drop.
write_random_case <- function(m_sample, n_features, id, scenario) {
  X <- make_random_matrix(m_sample, n_features)
  colnames(X) <- paste0("V", seq_len(n_features))
  frame <- data.frame(
    Date = seq_len(m_sample),
    critical_temp = rep(0, m_sample),
    X,
    check.names = FALSE,
    stringsAsFactors = FALSE
  )
  dir_path <- file.path(BENCH_ROOT, "matrices_random")
  if (!dir.exists(dir_path)) dir.create(dir_path, recursive = TRUE)
  path <- file.path(dir_path, paste0(id, ".rds"))
  saveRDS(frame, path, compress = FALSE)
  dataset_entry(id, path, m_sample, n_features, scenario)
}

#' Six random matrices saved as RDS so the existing pipelines can read them.
#' A dummy Date and critical_temp column are attached and then dropped by
#' the pipeline. The feature block is the N(0,1) matrix.
create_random_benchmark_matrices <- function(force = FALSE) {
  manifest_path <- file.path(BENCH_ROOT, "matrices_random", "manifest.rds")
  if (!force && file.exists(manifest_path)) {
    cases <- refresh_case_scaling(readRDS(manifest_path))
    saveRDS(cases, manifest_path, compress = FALSE)
    return(cases)
  }
  dir_path <- file.path(BENCH_ROOT, "matrices_random")
  if (!dir.exists(dir_path)) dir.create(dir_path, recursive = TRUE)

  cases <- list()
  for (i in seq_len(nrow(RANDOM_CASES))) {
    m_sample <- RANDOM_CASES$m_sample[i]
    n_features <- RANDOM_CASES$n_features[i]
    id <- sprintf("RAND_m%d_p%d", m_sample, n_features)
    case <- write_random_case(m_sample, n_features, id, "random")
    cases[[length(cases) + 1L]] <- case
    cat(sprintf(
      "[BENCH] Wrote %s (%d x %d random features)\n",
      case$path, m_sample, n_features
    ))
  }

  saveRDS(cases, manifest_path, compress = FALSE)
  manifest_csv <- do.call(rbind, lapply(cases, function(case) {
    data.frame(
      id = case$id,
      scenario = case$scenario,
      m_sample = case$m_sample,
      n_features = case$n_features,
      path = case$path,
      stringsAsFactors = FALSE
    )
  }))
  write.csv(
    manifest_csv,
    file.path(dir_path, "manifest.csv"),
    row.names = FALSE
  )
  cases
}

#' Cases for the active BENCH_DATA_SOURCE.
create_benchmark_matrices <- function(force = FALSE) {
  if (identical(BENCH_DATA_SOURCE, "random")) {
    return(create_random_benchmark_matrices(force = force))
  }
  if (identical(BENCH_DATA_SOURCE, "set10")) {
    return(create_set10_benchmark_matrices(force = force))
  }
  stop("BENCH_DATA_SOURCE must be \"set10\" or \"random\".")
}

restore_global <- function(name, value) {
  if (is.null(value)) {
    if (exists(name, envir = .GlobalEnv, inherits = FALSE)) {
      rm(list = name, envir = .GlobalEnv)
    }
  } else {
    assign(name, value, envir = .GlobalEnv)
  }
}

#' Wall time and peak heap for one solver call. Used only by this benchmark.
bench_time_call <- function(fn, ...) {
  args <- list(...)
  g0 <- gc(reset = TRUE)
  used_before_mib <- gc_heap_mib(g0, "used")
  t0 <- proc.time()
  value <- do.call(fn, args)
  dt <- proc.time() - t0
  g1 <- gc()
  peak_mib <- gc_heap_mib(g1, "max")
  list(
    value = value,
    runtime_s = unname(dt[["elapsed"]]),
    peak_memory_mib = unname(peak_mib),
    peak_memory_delta_mib = unname(peak_mib - used_before_mib)
  )
}

#' Time the same stages as the previous benchmark.
#' PCA: column centering and SVD only. The returned list keeps Xc and sv
#' alive for gc(), and Z = Xc %*% V is formed after the clock.
#' KPCA and KTPCA: kernel matrix and eigen only. Score projection stays outside.
#' The experiment runners do not record these stages.
install_stage_timers <- function(bucket, kernel_ids) {
  bucket$rows <- list()
  bucket$k_i <- 0L
  orig <- list(
    fit_pca = get("fit_pca", envir = .GlobalEnv),
    fit_kpca_kernel_eigen = get("fit_kpca_kernel_eigen", envir = .GlobalEnv),
    fit_ktpca_kernel_eigen = get("fit_ktpca_kernel_eigen", envir = .GlobalEnv)
  )
  note <- function(meas, stage, kernel_id) {
    bucket$rows[[length(bucket$rows) + 1L]] <- list(
      stage = stage,
      kernel_id = kernel_id,
      runtime_s = meas$runtime_s,
      peak_memory_mib = meas$peak_memory_mib
    )
  }
  next_kernel_id <- function() {
    bucket$k_i <- bucket$k_i + 1L
    if (bucket$k_i <= length(kernel_ids)) kernel_ids[[bucket$k_i]] else ""
  }
  assign("fit_pca", function(X_train_scaled, X_test_scaled) {
    meas <- bench_time_call(function(X_train_scaled, X_test_scaled) {
      mu <- colMeans(X_train_scaled)
      Xc <- sweep(X_train_scaled, 2, mu, "-")
      rank_max <- min(nrow(Xc), ncol(Xc))
      list(
        mu = mu,
        Xc = Xc,
        sv = base::svd(Xc, nu = rank_max, nv = rank_max)
      )
    }, X_train_scaled, X_test_scaled)
    note(meas, "pca_svd", "PCA")
    packed <- meas$value
    singular <- as.numeric(packed$sv$d)
    V_full <- packed$sv$v
    X_test_c <- sweep(X_test_scaled, 2, packed$mu, "-")
    list(
      mu = packed$mu,
      eigvals = singular^2,
      V = V_full,
      Z_train = packed$Xc %*% V_full,
      Z_test = X_test_c %*% V_full
    )
  }, envir = .GlobalEnv)
  assign("fit_kpca_kernel_eigen", function(X_train_scaled, kernel_obj) {
    kid <- next_kernel_id()
    meas <- bench_time_call(orig$fit_kpca_kernel_eigen, X_train_scaled, kernel_obj)
    note(meas, "kernel_eigen", kid)
    meas$value
  }, envir = .GlobalEnv)
  assign("fit_ktpca_kernel_eigen", function(X_c_train, kernel_obj) {
    kid <- next_kernel_id()
    meas <- bench_time_call(orig$fit_ktpca_kernel_eigen, X_c_train, kernel_obj)
    note(meas, "kernel_eigen", kid)
    meas$value
  }, envir = .GlobalEnv)
  orig
}

restore_stage_timers <- function(orig) {
  assign("fit_pca", orig$fit_pca, envir = .GlobalEnv)
  assign("fit_kpca_kernel_eigen", orig$fit_kpca_kernel_eigen, envir = .GlobalEnv)
  assign("fit_ktpca_kernel_eigen", orig$fit_ktpca_kernel_eigen, envir = .GlobalEnv)
}

#' Run one current experiment function at CER 0.95 on a single dataset entry.
#' Intrinsic metrics are off. KERNEL_IDS is restricted to BENCH_KERNELS.
#' collect_stages = TRUE times the SVD or kernel-eigen call from this file.
run_governed_pipeline <- function(runner, ds, method, collect_stages = FALSE) {
  ensure_bench_config()
  if (!is.function(runner)) stop("runner must be an experiment function.")
  saved <- list(
    DR_CONFIG_LOCKED = get0("DR_CONFIG_LOCKED", envir = .GlobalEnv, ifnotfound = NULL),
    CER_LIST = get0("CER_LIST", envir = .GlobalEnv, ifnotfound = NULL),
    KERNEL_IDS = get0("KERNEL_IDS", envir = .GlobalEnv, ifnotfound = NULL),
    RUN_INTRINSIC_METRICS = get0("RUN_INTRINSIC_METRICS", envir = .GlobalEnv, ifnotfound = NULL)
  )
  on.exit({
    for (name in names(saved)) restore_global(name, saved[[name]])
  }, add = TRUE)

  stage_bucket <- NULL
  if (isTRUE(collect_stages)) {
    stage_bucket <- new.env(parent = emptyenv())
    orig_fns <- install_stage_timers(stage_bucket, BENCH_KERNELS)
    on.exit(restore_stage_timers(orig_fns), add = TRUE)
  }

  run_base <- file.path(BENCH_ROOT, "runs", ds$id, tolower(method))
  run_dir <- build_run_dir(run_base)
  assign("DR_CONFIG_LOCKED", TRUE, envir = .GlobalEnv)
  assign("CER_LIST", 0.95, envir = .GlobalEnv)
  assign("KERNEL_IDS", BENCH_KERNELS, envir = .GlobalEnv)
  assign("RUN_INTRINSIC_METRICS", FALSE, envir = .GlobalEnv)
  out <- runner(datasets = list(ds), run_dir = run_dir)
  run_dir_out <- if (is.character(out) && length(out) == 1L && nzchar(out)) out else run_dir
  if (!isTRUE(collect_stages)) return(run_dir_out)
  list(run_dir = run_dir_out, stages = stage_bucket$rows)
}

kernel_short_name <- function(kernel_id, group) {
  if (kernel_id %in% names(POLY_RULES[[group]])) {
    return(POLY_RULES[[group]][[kernel_id]]$short)
  }
  GAUSSIAN_SCALES[[kernel_id]]$short
}

blank_benchmark_row <- function(m_sample, n_features) {
  row <- list(
    m_sample = as.integer(m_sample),
    n_features = as.integer(n_features),
    d_CER_0.95 = NA_integer_
  )
  for (kernel_id in BENCH_KERNELS) {
    if (kernel_id != "PL1") {
      row[[paste0("d_", kernel_id, "_CER_0.95")]] <- NA_integer_
    }
    row[[paste0(kernel_id, "_Runtime")]] <- NA_real_
    row[[paste0(kernel_id, "_Peak_Memory")]] <- NA_real_
  }
  row
}

#' d at CER 0.95 for one kernel short name in a pipeline summary.
d_at_cer_095 <- function(cer_rows, kernel_short) {
  hit <- cer_rows[cer_rows$kernel == kernel_short, , drop = FALSE]
  if (nrow(hit) < 1) return(NA_integer_)
  as.integer(hit$n_components_keep[1])
}

#' One wide row: d at CER 0.95, and SVD or kernel-eigen runtime / peak memory.
#' `d_CER_0.95` is PL1 (or the PCA SVD). Other kernels have `d_<kernel>_CER_0.95`.
#' `stages` is the list recorded by install_stage_timers.
benchmark_row_from_run <- function(case, run_dir, method, stages) {
  method_key <- tolower(method)
  summary_df <- read.csv(
    file.path(run_dir, sprintf("intrinsic_DR_summary_%s.csv", method_key)),
    stringsAsFactors = FALSE
  )
  row <- blank_benchmark_row(case$m_sample, case$n_features)
  cer_rows <- summary_df[abs(summary_df$cer - 0.95) < 1e-8, , drop = FALSE]
  stage_match <- function(stage, kernel_id = NULL) {
    Filter(function(item) {
      identical(item$stage, stage) &&
        (is.null(kernel_id) || identical(item$kernel_id, kernel_id))
    }, stages)
  }

  if (method == "PCA") {
    hit <- stage_match("pca_svd")
    row$d_CER_0.95 <- d_at_cer_095(cer_rows, "PCA")
    if (length(hit) >= 1L) {
      row$PL1_Runtime <- hit[[1L]]$runtime_s
      row$PL1_Peak_Memory <- hit[[1L]]$peak_memory_mib
    }
    return(row)
  }

  for (kernel_id in BENCH_KERNELS) {
    d_value <- d_at_cer_095(cer_rows, kernel_short_name(kernel_id, case$group))
    if (kernel_id == "PL1") {
      row$d_CER_0.95 <- d_value
    } else {
      row[[paste0("d_", kernel_id, "_CER_0.95")]] <- d_value
    }
  }
  for (kernel_id in BENCH_KERNELS) {
    hit <- stage_match("kernel_eigen", kernel_id)
    if (length(hit) >= 1L) {
      row[[paste0(kernel_id, "_Runtime")]] <- hit[[1L]]$runtime_s
      row[[paste0(kernel_id, "_Peak_Memory")]] <- hit[[1L]]$peak_memory_mib
    }
  }
  row
}

write_benchmark_table <- function(rows, method) {
  if (length(rows) == 0) stop("No benchmark rows for ", method)
  table_df <- do.call(rbind, lapply(rows, function(row) {
    as.data.frame(row, stringsAsFactors = FALSE)
  }))
  out_path <- file.path(BENCH_ROOT, sprintf("benchmark_stages_%s.csv", tolower(method)))
  if (!dir.exists(BENCH_ROOT)) dir.create(BENCH_ROOT, recursive = TRUE)
  write.csv(table_df, out_path, row.names = FALSE)
  cat(sprintf("[BENCH] %s -> %s\n", method, out_path))
  invisible(out_path)
}

benchmark_method <- function(runner, method, cases = NULL) {
  if (is.null(cases)) cases <- create_benchmark_matrices()
  rows <- list()
  for (case in cases) {
    cat(sprintf(
      "[BENCH] %s %s m=%d p=%d\n",
      method, case$id, case$m_sample, case$n_features
    ))
    packed <- run_governed_pipeline(runner, case, method, collect_stages = TRUE)
    rows[[length(rows) + 1L]] <- benchmark_row_from_run(
      case, packed$run_dir, method, packed$stages
    )
  }
  write_benchmark_table(rows, method)
}

benchmark_pca <- function(cases = NULL) {
  benchmark_method(run_pca_experiment, "PCA", cases)
}

benchmark_kpca <- function(cases = NULL) {
  benchmark_method(run_kpca_experiment, "KPCA", cases)
}

benchmark_ktpca <- function(cases = NULL) {
  benchmark_method(run_ktpca_experiment, "KTPCA", cases)
}

read_train_scores <- function(path) {
  frame <- read.csv(path, check.names = FALSE, stringsAsFactors = FALSE)
  frame <- frame[frame$Set == "Training", , drop = FALSE]
  pc_cols <- grep("^PC[0-9]+$", names(frame), value = TRUE)
  as.matrix(frame[, pc_cols, drop = FALSE])
}

align_sign <- function(reference, other) {
  d <- min(ncol(reference), ncol(other))
  reference <- reference[, seq_len(d), drop = FALSE]
  other <- other[, seq_len(d), drop = FALSE]
  for (j in seq_len(d)) {
    if (sum(reference[, j] * other[, j]) < 0) other[, j] <- -other[, j]
  }
  list(reference = reference, other = other)
}

score_gap <- function(reference, other) {
  aligned <- align_sign(reference, other)
  residual <- aligned$reference - aligned$other
  denom <- sqrt(sum(aligned$reference^2))
  if (!is.finite(denom) || denom == 0) denom <- 1
  list(
    max_abs = max(abs(residual)),
    rel_frobenius = sqrt(sum(residual^2)) / denom,
    n_components = ncol(aligned$reference)
  )
}

positive_eigenvalues <- function(path) {
  vals <- scan(path, quiet = TRUE)
  vals <- vals[is.finite(vals) & vals > 0]
  vals
}

eigenvalue_gap <- function(reference, other) {
  d <- min(length(reference), length(other))
  if (d == 0) return(list(max_abs = NA_real_, rel_max = NA_real_))
  ref <- reference[seq_len(d)]
  oth <- other[seq_len(d)]
  scale <- max(abs(ref))
  if (!is.finite(scale) || scale == 0) scale <- 1
  list(
    max_abs = max(abs(ref - oth)),
    rel_max = max(abs(ref - oth)) / scale
  )
}

#' Compare PCA, KPCA-PL1, and KTPCA-PL1.
#'
#' With BENCH_DATA_SOURCE "random" (the default), the matrix is N(0,1)
#' of size m_sample by n_features. With "set10", the first m_sample rows of
#' data/NEW_WAY/SC.xlsx are used and n_features is ignored.
#'
#' Linear PL1 is the dot product. After the shared train-only mean-centering:
#' KTPCA-PL1 scores match PCA scores up to a column sign.
#' KPCA-PL1 scores match PCA scores up to a column sign and a factor
#' sqrt(m_train), because kernlab returns K_c %*% u / sqrt(lambda / m).
compare_pca_kpca_ktpca <- function(m_sample = 200L, n_features = 20L) {
  ensure_bench_config()
  m_sample <- as.integer(m_sample)
  if (identical(BENCH_DATA_SOURCE, "random")) {
    n_features <- as.integer(n_features)
    if (m_sample < 10L) stop("m_sample must be at least 10.")
    if (n_features < 1L) stop("n_features must be at least 1.")
    id <- sprintf("RAND_compare_m%d_p%d", m_sample, n_features)
    case <- write_random_case(m_sample, n_features, id, "compare_pl1")
  } else if (identical(BENCH_DATA_SOURCE, "set10")) {
    raw <- read_set10_table()
    if (nrow(raw) < m_sample) stop("SET10 does not have ", m_sample, " rows.")
    feat_names <- set10_feature_names(raw)
    slice <- raw[seq_len(m_sample), set10_keep_columns(raw, feat_names), drop = FALSE]
    id <- sprintf("SET10_compare_m%d_p%d", m_sample, length(feat_names))
    path <- write_bench_rds(slice, paste0(id, ".rds"))
    case <- dataset_entry(id, path, m_sample, length(feat_names), "compare_pl1")
  } else {
    stop("BENCH_DATA_SOURCE must be \"random\" or \"set10\".")
  }

  dirs <- list(
    PCA = run_governed_pipeline(run_pca_experiment, case, "PCA"),
    KPCA = run_governed_pipeline(run_kpca_experiment, case, "KPCA"),
    KTPCA = run_governed_pipeline(run_ktpca_experiment, case, "KTPCA")
  )
  pl1_short <- kernel_short_name("PL1", case$group)
  pca_proj <- file.path(dirs$PCA, case$id, "PCA", "PCA", "cer_0.95", "projected_data.csv")
  kpca_proj <- file.path(dirs$KPCA, case$id, "KPCA", pl1_short, "cer_0.95", "projected_data.csv")
  ktpca_proj <- file.path(dirs$KTPCA, case$id, "KTPCA", pl1_short, "cer_0.95", "projected_data.csv")
  pca_z <- read_train_scores(pca_proj)
  kpca_z <- read_train_scores(kpca_proj)
  ktpca_z <- read_train_scores(ktpca_proj)
  m_train <- nrow(pca_z)
  kpca_z <- kpca_z / sqrt(m_train)

  gap_kpca <- score_gap(pca_z, kpca_z)
  gap_ktpca <- score_gap(pca_z, ktpca_z)
  eig_pca <- positive_eigenvalues(file.path(dirs$PCA, case$id, "PCA", "PCA", "eigenvalues.csv"))
  eig_kpca <- positive_eigenvalues(file.path(dirs$KPCA, case$id, "KPCA", pl1_short, "eigenvalues.csv"))
  eig_ktpca <- positive_eigenvalues(file.path(dirs$KTPCA, case$id, "KTPCA", pl1_short, "eigenvalues.csv"))
  eig_gap_kpca <- eigenvalue_gap(eig_pca, eig_kpca)
  eig_gap_ktpca <- eigenvalue_gap(eig_pca, eig_ktpca)

  d_pca <- ncol(pca_z)
  d_kpca <- ncol(read_train_scores(kpca_proj))
  d_ktpca <- ncol(ktpca_z)
  matched <- d_pca == d_kpca && d_pca == d_ktpca &&
    gap_kpca$rel_frobenius < 1e-5 && gap_ktpca$rel_frobenius < 1e-5 &&
    eig_gap_kpca$rel_max < 1e-5 && eig_gap_ktpca$rel_max < 1e-5

  result <- data.frame(
    m_sample = m_sample,
    n_features = case$n_features,
    m_train = m_train,
    d_pca = d_pca,
    d_kpca_pl1 = d_kpca,
    d_ktpca_pl1 = d_ktpca,
    kpca_score_scale = sqrt(m_train),
    max_abs_kpca_pl1 = gap_kpca$max_abs,
    rel_frobenius_kpca_pl1 = gap_kpca$rel_frobenius,
    max_abs_ktpca_pl1 = gap_ktpca$max_abs,
    rel_frobenius_ktpca_pl1 = gap_ktpca$rel_frobenius,
    rel_eigen_kpca_pl1 = eig_gap_kpca$rel_max,
    rel_eigen_ktpca_pl1 = eig_gap_ktpca$rel_max,
    pl1_match = matched,
    stringsAsFactors = FALSE
  )
  if (!dir.exists(BENCH_ROOT)) dir.create(BENCH_ROOT, recursive = TRUE)
  out_path <- file.path(BENCH_ROOT, "compare_pl1_pca_kpca_ktpca.csv")
  write.csv(result, out_path, row.names = FALSE)
  cat(sprintf(
    "[BENCH] PL1 match=%s | d PCA/KPCA/KTPCA = %d/%d/%d | rel score KPCA=%.3e KTPCA=%.3e | %s\n",
    matched, d_pca, d_kpca, d_ktpca,
    gap_kpca$rel_frobenius, gap_ktpca$rel_frobenius, out_path
  ))
  invisible(result)
}
