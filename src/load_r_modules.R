# Author: Loi Ngo Thanh
# Load the modular intrinsic DR tree.
#
# Task:
#   Locate this tree, load the required packages, and source every module
#   used by PCA, KPCA, and KTPCA. Folder name may be `r-src` or `src`.
#   Run from the project root (the directory that contains `data/`).
#
#   source("r-src/load_r_modules.R")
#   source("src/load_r_modules.R")
#   Rscript path/to/runner/experiment_kpca.R
#
# Reads:  R source files in this tree (config_dr.R, data/, preprocessing/,
#         dr/, metric/, utils/, runner/).
# Writes: none.
#
# Algorithm / I/O packages attached here (tree-level import; R modules:
#   kernlab   kernel objects and kernelMatrix used by dr/kernels.R,
#             dr/kpca.R, and dr/ktpca.R
#   jsonlite  JSON artifacts and cached subsample indices
#   readxl    governed .xlsx dataset tables
#   openxlsx  variance and component workbooks
# base::svd and base::eigen need no library() call.
# stats::dist and stats::cor are attached by default in a normal R session.

.r_modules_loading <- TRUE

.r_is_src_root <- function(path) {
  is.character(path) && length(path) == 1L &&
    dir.exists(path) &&
    file.exists(file.path(path, "config_dr.R")) &&
    file.exists(file.path(path, "load_r_modules.R"))
}

.r_locate_src_root <- function() {
  if (exists(".r_src_root", envir = .GlobalEnv, inherits = FALSE)) {
    root <- get(".r_src_root", envir = .GlobalEnv)
    if (.r_is_src_root(root)) return(normalizePath(root, winslash = "/"))
  }

  ofiles <- character()
  if (sys.nframe() > 0L) {
    for (i in seq_len(sys.nframe())) {
      ofile <- sys.frame(i)$ofile
      if (!is.null(ofile) && nzchar(ofile)) ofiles <- c(ofiles, ofile)
    }
  }
  args <- commandArgs(trailingOnly = FALSE)
  file_arg <- sub("^--file=", "", grep("^--file=", args, value = TRUE))
  if (length(file_arg)) ofiles <- c(ofiles, file_arg)

  for (p in ofiles) {
    cand <- p
    if (!file.exists(cand)) cand <- file.path(getwd(), p)
    if (!file.exists(cand)) next
    d <- dirname(normalizePath(cand, winslash = "/"))
    for (step in seq_len(6L)) {
      if (.r_is_src_root(d)) return(normalizePath(d, winslash = "/"))
      parent <- dirname(d)
      if (identical(parent, d)) break
      d <- parent
    }
  }

  cwd <- getwd()
  for (p in c(
    file.path(cwd, "r-src"),
    file.path(cwd, "src"),
    cwd
  )) {
    if (.r_is_src_root(p)) return(normalizePath(p, winslash = "/"))
  }

  stop(
    "Cannot locate the R source tree. Expected config_dr.R and ",
    "load_r_modules.R in a folder named 'r-src' or 'src', or in getwd(). ",
    "Run from the project root (the directory that contains data/)."
  )
}

r_is_cli_entry <- function(basename_expected) {
  args <- commandArgs(trailingOnly = FALSE)
  f <- sub("^--file=", "", grep("^--file=", args, value = TRUE))
  if (!length(f)) return(FALSE)
  identical(basename(f[[1L]]), basename_expected)
}

.r_src_root <- .r_locate_src_root()

source_r <- function(...) {
  path <- do.call(file.path, c(list(.r_src_root), list(...)))
  if (!file.exists(path)) stop("Missing module: ", path)
  source(path, local = FALSE)
}

source_r("config_dr.R")

library(jsonlite)
library(kernlab)
library(readxl)
library(openxlsx)

source_r("utils", "io.R")
source_r("utils", "complexity.R")
source_r("data", "load.R")
source_r("preprocessing", "split_scale.R")
source_r("dr", "spectrum.R")
source_r("dr", "kernels.R")
source_r("dr", "pca.R")
source_r("dr", "kpca.R")
source_r("dr", "ktpca.R")
source_r("metric", "intrinsic.R")
source_r("runner", "common.R")
source_r("runner", "experiment_pca.R")
source_r("runner", "experiment_kpca.R")
source_r("runner", "experiment_ktpca.R")

.r_modules_loading <- FALSE
invisible(TRUE)
