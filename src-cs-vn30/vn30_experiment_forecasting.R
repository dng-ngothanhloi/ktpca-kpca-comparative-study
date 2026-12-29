# Author: Thanh Do Van
############################################################
# VN30 KTPCA-LSTM experiment orchestrator
#
# Keeps step filenames 01_KTPCA_SETUP.R ... 06_BUILD_LSTMF_AND_DM.R.
# Writes artifacts to artifacts/cs_vn30/{run_id}/{kernel}/.
#
# Six files always participate; CLI --steps only lists runnable I/O steps:
#   01 KTPCA setup          (run)
#   02 LSTM utils           (library; sourced by 04 and 05)
#   03 expanding validation (library; sourced by 04)
#   04 LSTM grid search     (run)
#   05 test forecast        (run)
#   06 assemble + DM Holm   (run)
#
# Examples:
#   Rscript src-cs-vn30/vn30_experiment_forecasting.R --kernels GA3 --steps 01
#   Rscript src-cs-vn30/vn30_experiment_forecasting.R --kernels all --steps 06
#   Rscript src-cs-vn30/vn30_experiment_forecasting.R --kernels all --steps 01,04,05,06 --sigma-lock TRUE
#   Rscript src-cs-vn30/vn30_experiment_forecasting.R --kernels all --steps 01,04,05,06 --sigma-lock TRUE
#   Rscript src-cs-vn30/vn30_experiment_forecasting.R --kernels all --steps 05 --lstm-models reload
############################################################

cs_this_dir <- local({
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

# config_cs.R sources env/activate.R and links the locked baseline stack
# when src-cs-vn30/renv/library or src-cs-vn30/.venv is present.
source(file.path(cs_this_dir, "config_cs.R"), local = FALSE)

CS_STEP_FILES <- c(
  "01" = "01_KTPCA_SETUP.R",
  "04" = "04_GRID_SEARCH.R",
  "05" = "05_TEST_FORECAST.R",
  "06" = "06_BUILD_LSTMF_AND_DM.R"
)

cs_parse_cli <- function(args = commandArgs(trailingOnly = TRUE)) {
  if (length(args) == 1L && args[[1]] %in% c("-h", "--help", "help")) {
    return(list(help = TRUE))
  }
  out <- list(
    help = FALSE,
    kernels = "all",
    steps = "01,04,05,06",
    run_id = NULL,
    run_id_specified = FALSE,
    sigma_lock = SIGMA_LOCK,
    data_file = NULL,
    target = NULL,
    lstm_models = "override"
  )
  if (!length(args)) {
    return(out)
  }
  i <- 1L
  while (i <= length(args)) {
    key <- args[[i]]
    if (key %in% c("-h", "--help")) {
      out$help <- TRUE
      i <- i + 1L
      next
    }
    if (i == length(args) || startsWith(args[[i + 1L]], "--")) {
      stop("Missing value for ", key)
    }
    val <- args[[i + 1L]]
    if (key == "--kernels") out$kernels <- val
    else if (key == "--steps") out$steps <- val
    else if (key %in% c("--run-id", "--run_id")) {
      out$run_id <- val
      out$run_id_specified <- TRUE
    }
    else if (key %in% c("--sigma-lock", "--sigma_lock")) {
      out$sigma_lock <- toupper(val) %in% c("TRUE", "1", "YES")
    } else if (key %in% c("--data-file", "--data_file")) {
      out$data_file <- val
    } else if (key == "--target") {
      out$target <- val
    } else if (key %in% c("--lstm-models", "--lstm_models")) {
      out$lstm_models <- val
    } else {
      stop("Unknown argument: ", key)
    }
    i <- i + 2L
  }
  out
}

cs_print_usage <- function() {
  cat(
    "VN30 KTPCA-LSTM pipeline (config: src-cs-vn30/config_cs.R)\n",
    "\n",
    "Six steps (02 and 03 are libraries, not CLI flags):\n",
    "  01  01_KTPCA_SETUP.R         KTPCA: split, kernel, choose d, write objects\n",
    "  02  02_LSTM_UTILS.R          LSTM helpers; sourced by 04 and 05\n",
    "  03  03_VALIDATION.R          Expanding-window validation; sourced by 04\n",
    "  04  04_GRID_SEARCH.R         Best LSTM lag/batch/lr *inside this kernel*\n",
    "  05  05_TEST_FORECAST.R       Test expanding-window forecasts\n",
    "  06  06_BUILD_LSTMF_AND_DM.R  Join 6 kernels; Diebold-Mariano + Holm\n",
    "\n",
    "No step picks a 'best kernel'.  04 only tunes LSTM per kernel.  06 only\n",
    "tests pairwise forecast-error equality.  Rank TestRMSE yourself if needed.\n",
    "\n",
    "Usage:\n",
    "  Rscript src-cs-vn30/vn30_experiment_forecasting.R\n",
    "      # = --kernels all --steps 01,04,05,06  and SIGMA_LOCK from config_cs.R\n",
    "  Rscript src-cs-vn30/vn30_experiment_forecasting.R --kernels GA3 --steps 01\n",
    "  Rscript src-cs-vn30/vn30_experiment_forecasting.R --kernels all --steps 06\n",
    "  Rscript src-cs-vn30/vn30_experiment_forecasting.R --data-file DJI.xlsx --target Close --sigma-lock FALSE --steps 01\n",
    "\n",
    "Options:\n",
    "  --kernels     all | comma list from KERNEL_LIST in config_cs.R\n",
    "  --steps       01,04,05,06  (02/03 are auto-sourced libraries)\n",
    "  --run-id      folder under ARTIFACTS_DIR\n",
    "                omit: 01/full pipeline -> new timestamp;\n",
    "                      04/05/06 only -> latest existing run\n",
    "  --sigma-lock  TRUE|FALSE  (default: SIGMA_LOCK in config_cs.R)\n",
    "  --data-file   e.g. VN30.xlsx | DJI.xlsx | SP500.xlsx\n",
    "  --target      price column used as Y, e.g. VN30 | Close\n",
    "  --lstm-models override|reload\n",
    "                override: train step 05 and replace latest models (default)\n",
    "                reload:   forecast step 05 from saved models; CLI only\n",
    "  --help\n",
    "\n",
    "No arguments: full 6-kernel pipeline.  Edit CONSTANTS in config_cs.R.\n",
    "Steps 04 and 05 need keras3/tensorflow and take a long time.\n",
    sep = ""
  )
}

cs_parse_kernels <- function(spec) {
  spec <- trimws(spec)
  if (identical(tolower(spec), "all")) return(KERNEL_LIST)
  ks <- trimws(unlist(strsplit(spec, ",", fixed = TRUE)))
  ks <- ks[nzchar(ks)]
  bad <- setdiff(ks, KERNEL_LIST)
  if (length(bad)) stop("Unknown kernel(s): ", paste(bad, collapse = ", "))
  ks
}

cs_parse_steps <- function(spec) {
  steps <- trimws(unlist(strsplit(spec, ",", fixed = TRUE)))
  steps <- steps[nzchar(steps)]
  steps <- sprintf("%02d", as.integer(steps))
  if (any(steps %in% c("02", "03"))) {
    cat("Note: 02 and 03 are libraries sourced by 04/05; not separate CLI steps.\n")
    steps <- setdiff(steps, c("02", "03"))
  }
  allowed <- names(CS_STEP_FILES)
  bad <- setdiff(steps, allowed)
  if (length(bad)) {
    stop("Unknown step(s): ", paste(bad, collapse = ", "),
         " (runnable: 01,04,05,06; libraries: 02,03)")
  }
  if (!length(steps)) stop("No runnable steps left (01,04,05,06)")
  steps
}

cs_new_run_id <- function() {
  format(Sys.time(), "%Y%m%d_%H%M%S")
}

cs_list_run_ids <- function() {
  if (!dir.exists(ARTIFACTS_DIR)) return(character(0))
  dirs <- list.dirs(ARTIFACTS_DIR, full.names = FALSE, recursive = FALSE)
  dirs <- dirs[nzchar(dirs)]
  if (!length(dirs)) return(character(0))
  keep <- vapply(dirs, function(d) {
    file.exists(file.path(ARTIFACTS_DIR, d, "run_config.json"))
  }, logical(1))
  dirs[keep]
}

cs_latest_run_id <- function() {
  ids <- cs_list_run_ids()
  if (!length(ids)) {
    stop(
      "No existing run under ", ARTIFACTS_DIR,
      ". Run --steps 01 first, or pass --run-id."
    )
  }
  ts <- ids[grepl("^[0-9]{8}_[0-9]{6}$", ids)]
  if (length(ts)) return(max(ts))
  mtimes <- file.info(file.path(ARTIFACTS_DIR, ids))$mtime
  ids[[which.max(as.numeric(mtimes))]]
}

cs_resolve_run_id <- function(step_vec, run_id = NULL, specified = FALSE) {
  if (isTRUE(specified)) {
    if (is.null(run_id) || !nzchar(run_id)) stop("--run-id is empty")
    if (!("01" %in% step_vec)) {
      run_path <- file.path(ARTIFACTS_DIR, run_id)
      if (!dir.exists(run_path)) {
        stop("RUN_ID not found for steps 04/05/06: ", run_path)
      }
    }
    return(run_id)
  }
  env_run <- Sys.getenv("CS_RUN_ID", unset = "")
  if (nzchar(env_run)) return(env_run)
  if ("01" %in% step_vec) return(cs_new_run_id())
  latest <- cs_latest_run_id()
  cat("No --run-id: reusing latest run", latest, "\n")
  latest
}

cs_source_step <- function(step) {
  f <- file.path(SRC_DIR, CS_STEP_FILES[[step]])
  if (!file.exists(f)) stop("Missing step file: ", f)
  cat("\n========== source ", basename(f), " ==========\n", sep = "")
  source(f, local = FALSE)
}

run_vn30_experiment <- function(
    kernels = "all",
    steps = "01,04,05,06",
    run_id = NULL,
    run_id_specified = FALSE,
    sigma_lock = NULL,
    data_file = NULL,
    target = NULL,
    lstm_models = "override"
) {
  if (!is.null(sigma_lock)) SIGMA_LOCK <<- isTRUE(sigma_lock)
  lstm_model_mode <- cs_normalize_lstm_model_mode(lstm_models)
  CS_LSTM_MODEL_MODE <<- lstm_model_mode
  if (!is.null(data_file) && nzchar(data_file)) {
    DATA_FILE <<- data_file
    DATA_PATH <<- cs_resolve_data_path(DATA_FILE, "")
  }
  if (!is.null(target) && nzchar(target)) TARGET_COL <<- target
  kernel_vec <- cs_parse_kernels(kernels)
  step_vec <- cs_parse_steps(steps)
  RUN_ID <<- cs_resolve_run_id(step_vec, run_id, run_id_specified)
  cs_refresh_paths()
  dir.create(RUN_DIR, recursive = TRUE, showWarnings = FALSE)
  if ("01" %in% step_vec || !file.exists(file.path(RUN_DIR, "run_config.json"))) {
    cs_write_run_config()
  }
  cat("RUN_ID        :", RUN_ID, "\n")
  cat("ARTIFACTS_DIR :", ARTIFACTS_DIR, "\n")
  cat("RUN_DIR       :", RUN_DIR, "\n")
  cat("DATA_FILE     :", DATA_FILE, "\n")
  cat("DATA_PATH     :", DATA_PATH, "\n")
  cat("TARGET_COL    :", TARGET_COL, "\n")
  cat("SIGMA_LOCK    :", SIGMA_LOCK, "\n")
  cat("Kernels       :", paste(kernel_vec, collapse = ", "), "\n")
  cat("Steps         :", paste(step_vec, collapse = ", "), "\n")
  cat("LSTM_MODELS   :", lstm_model_mode, "\n")
  if ("04" %in% step_vec || ("05" %in% step_vec && !identical(lstm_model_mode, "reload"))) {
    cat("Note: steps 04/05 train LSTM expanding windows and can take hours.\n")
  }
  if (identical(lstm_model_mode, "reload") && !("05" %in% step_vec)) {
    stop("--lstm-models reload requires --steps 05")
  }

  per_kernel <- intersect(step_vec, c("01", "04", "05"))
  if (length(per_kernel)) {
    for (k in kernel_vec) {
      KERNEL_ID <<- k
      cs_ensure_kernel_dir()
      cat("\n########## KERNEL", k, "->", KERNEL_DIR, "##########\n")
      if ("01" %in% step_vec) cs_source_step("01")
      if ("04" %in% step_vec) cs_source_step("04")
      if ("05" %in% step_vec) cs_source_step("05")
    }
  }
  if ("06" %in% step_vec) {
    KERNEL_ID <<- kernel_vec[[1]]
    cs_refresh_paths()
    dir.create(COMPARE_DIR, recursive = TRUE, showWarnings = FALSE)
    cs_source_step("06")
  }
  cat("\nDone. Artifacts:", RUN_DIR, "\n")
  invisible(RUN_DIR)
}

cs_is_main <- (length(sys.frames()) == 0L)
if (cs_is_main) {
  cli <- cs_parse_cli()
  if (isTRUE(cli$help)) {
    cs_print_usage()
    quit(save = "no", status = 0L)
  }
  run_vn30_experiment(
    kernels = cli$kernels,
    steps = cli$steps,
    run_id = cli$run_id,
    run_id_specified = cli$run_id_specified,
    sigma_lock = cli$sigma_lock,
    data_file = cli$data_file,
    target = cli$target,
    lstm_models = cli$lstm_models
  )
}
