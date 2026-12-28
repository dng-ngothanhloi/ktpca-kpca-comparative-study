# Author: Loi Ngo Thanh
# Task:
#   Read one dataset table and extract the numeric feature matrix plus target.
#   RDS is the fast path used by the benchmark; csv and xlsx stay available
#   for the governed files.
#
# Reads:  the path given by the caller, typically:
#         data/NEW_WAY/*.xlsx
#         artifacts/benchmark_hamnhan/matrices/*.rds
#         artifacts/benchmark_hamnhan/matrices_random/*.rds
# Writes: none.
#
#' Read a dataset table. RDS is the fast path used by the benchmark;
#' csv and xlsx stay available for the governed files.
load_dataset_table <- function(path) {
  ext <- tolower(tools::file_ext(path))
  raw <- if (ext == "rds") {
    as.data.frame(readRDS(path), stringsAsFactors = FALSE)
  } else if (ext %in% c("csv", "txt")) {
    as.data.frame(read.csv(path, check.names = FALSE, stringsAsFactors = FALSE))
  } else {
    as.data.frame(readxl::read_excel(path))
  }
  if (ncol(raw) >= 1) {
    names(raw)[1] <- sub("^\ufeff", "", names(raw)[1], useBytes = FALSE)
  }
  raw
}

#' Numeric feature matrix and target, dropping date and target columns.
select_feature_matrix <- function(raw, ds) {
  feat_cols <- setdiff(names(raw), c(ds$target_col, DATE_COL_NAMES))
  feat_cols <- feat_cols[sapply(raw[, feat_cols, drop = FALSE], is.numeric)]
  X <- as.matrix(raw[, feat_cols, drop = FALSE])
  storage.mode(X) <- "double"
  list(X = X, y = raw[[ds$target_col]], feature_cols = feat_cols)
}
