# Author: Thanh Do Van
# Maintainer: Loi Ngo Thanh
# Date: 2026-12-28
# Description: This script is used to build the LSTMF and DM model for the VN30 dataset.
############################################################
# Assemble test forecasts from six kernels, then
# Diebold-Mariano (h=1, power=2) + Holm.
#
# Input:  {RUN_DIR}/{kernel}/test_forecasts.csv produced by step 05
# Output: {RUN_DIR}/compare/forecast_panel.csv
#         {RUN_DIR}/compare/dm_holm.csv
#         {RUN_DIR}/compare/kernel_summary.csv
############################################################

if (!exists("CS_CONFIG_LOCKED") || !isTRUE(CS_CONFIG_LOCKED) ||
    !exists("cs_refresh_paths", mode = "function")) {
  src_cs <- local({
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
  source(file.path(src_cs, "config_cs.R"), local = FALSE)
}

library(openxlsx)

cs_refresh_paths()
dir.create(COMPARE_DIR, recursive = TRUE, showWarnings = FALSE)

# forecast::dm.test with h=1, power=2, two.sided.
# At h=1 the Bartlett HAC has lag 0, so variance is sample var(d).
if (!exists("dm_test_h1", mode = "function")) {
  dm_test_h1 <- function(e1, e2, power = 2) {
    d <- abs(as.numeric(e1))^power - abs(as.numeric(e2))^power
    n <- length(d)
    if (n < 3L || any(!is.finite(d))) {
      return(NULL)
    }
    vard <- stats::var(d)
    if (!is.finite(vard) || vard <= 0) {
      return(NULL)
    }
    stat <- mean(d) / sqrt(vard / n)
    pval <- 2 * stats::pt(-abs(stat), df = n - 1L)
    list(statistic = stat, p.value = pval)
  }
}

cs_forecast_paths <- function() {
  art <- vapply(
    KERNEL_IDS,
    function(k) file.path(RUN_DIR, k, CS_ARTIFACT_FILES$test_forecasts),
    character(1)
  )
  names(art) <- KERNEL_IDS
  if (all(file.exists(art))) return(art)
  missing_art <- names(art)[!file.exists(art)]
  stop(
    "Need test_forecasts.csv from step 05 for all kernels.\nMissing artifacts: ",
    paste(missing_art, collapse = ", ")
  )
}

kernel_files <- cs_forecast_paths()
fc <- lapply(kernel_files, function(p) {
  if (!file.exists(p)) stop("Missing forecast file: ", p)
  read.csv(p)
})

n <- nrow(fc[[1]])
actual <- as.numeric(fc[[1]]$Actual)
for (nm in names(fc)) {
  stopifnot(nrow(fc[[nm]]) == n)
  if (!isTRUE(all.equal(as.numeric(fc[[nm]]$Actual), actual))) {
    stop("Actual column mismatch in ", kernel_files[[nm]])
  }
}

pred <- sapply(fc, function(d) as.numeric(d$Forecast))
sqerr <- (pred - actual)^2
rmse <- sqrt(colMeans(sqerr))
mae <- colMeans(abs(pred - actual))

panel <- data.frame(Actual = actual, pred, check.names = FALSE)
write.csv(panel, file.path(COMPARE_DIR, "forecast_panel.csv"), row.names = FALSE)

wb <- createWorkbook()
addWorksheet(wb, "Sheet1")
headers <- c("Actual", names(kernel_files), "", names(kernel_files))
writeData(wb, 1, t(headers), startRow = 1, startCol = 1, colNames = FALSE)
writeData(wb, 1, panel, startRow = 2, startCol = 1, colNames = FALSE)
writeData(wb, 1, as.data.frame(sqerr), startRow = 2, startCol = 9, colNames = FALSE)
writeData(wb, 1, t(as.numeric(rmse)), startRow = n + 3, startCol = 9, colNames = FALSE)
saveWorkbook(wb, file.path(COMPARE_DIR, "forecast_panel.xlsx"), overwrite = TRUE)

errors <- sweep(pred, 1, actual, FUN = "-")
pairs <- character(0)
dm_stats <- numeric(0)
p_values <- numeric(0)
status <- character(0)
k <- ncol(pred)
kn <- colnames(pred)

for (i in seq_len(k - 1L)) {
  for (j in (i + 1L):k) {
    pairs <- c(pairs, paste(kn[[i]], "vs", kn[[j]]))
    e1 <- errors[, i]
    e2 <- errors[, j]
    if (isTRUE(all.equal(e1, e2))) {
      dm_stats <- c(dm_stats, NA_real_)
      p_values <- c(p_values, NA_real_)
      status <- c(status, "Variance zero or invalid")
      next
    }
    test <- dm_test_h1(e1, e2, power = 2)
    if (is.null(test)) {
      dm_stats <- c(dm_stats, NA_real_)
      p_values <- c(p_values, NA_real_)
      status <- c(status, "Variance zero or invalid")
    } else {
      dm_stats <- c(dm_stats, as.numeric(test$statistic))
      p_values <- c(p_values, test$p.value)
      status <- c(status, "OK")
    }
  }
}

p_adj <- p.adjust(p_values, method = "holm")
results <- data.frame(
  Pair = pairs,
  DM_stat = dm_stats,
  Raw_p = p_values,
  Corrected_p = p_adj,
  Significant = ifelse(is.na(p_adj), NA, p_adj < 0.05),
  Status = status,
  stringsAsFactors = FALSE
)

write.csv(results, file.path(COMPARE_DIR, "dm_holm.csv"), row.names = FALSE)

for (nm in names(fc)) {
  p <- file.path(RUN_DIR, nm, CS_ARTIFACT_FILES$summary)
  if (!file.exists(p)) next
  d <- read.csv(p, stringsAsFactors = FALSE)
  if ("TestRMSE" %in% names(d) && all(is.na(d$TestRMSE))) {
    d$TestRMSE <- as.numeric(rmse[[nm]])
  }
  if (!"TestMAE" %in% names(d)) d$TestMAE <- NA_real_
  if (all(is.na(d$TestMAE))) d$TestMAE <- as.numeric(mae[[nm]])
  write.csv(d, p, row.names = FALSE)
}

kernel_summary <- data.frame(
  KernelId = names(fc),
  TestRMSE = as.numeric(rmse),
  TestMAE = as.numeric(mae),
  TestObservations = n,
  stringsAsFactors = FALSE
)
write.csv(kernel_summary, file.path(COMPARE_DIR, "kernel_summary.csv"), row.names = FALSE)

cat("Forecast panel and DM Holm written to", COMPARE_DIR, "\n")
print(rmse)
cat("\nHolm DM results:\n")
print(results)
