# Author: Loi Ngo Thanh
# Task:
#   Estimate rho^2 from the mean 1-NN squared distance, then build the
#   governed polynomial (PL1-PL3) and Gaussian (GA1-GA3) kernels used by
#   KPCA and KTPCA. KERNEL_IDS may restrict the set.
#
# Algorithm libraries:
#   Calls use package::function.
#   stats::dist         Euclidean pairwise distances for the 1-NN rho^2
#                       estimator. stats is attached by default; the
#                       prefix still names the package.
#   kernlab::rbfdot     Gaussian kernel, sigma = 1 / (2 * scale * rho^2).
#   kernlab::polydot    polynomial kernel (degree, gamma, coef0).
#                       kernlab is attached by load_r_modules.R.
#
# Reads:  none.
# Writes: none.

rho2_1nn <- function(mat) {
  mat <- as.matrix(mat)
  n <- nrow(mat)
  if (n < 2) stop("[rho2_1nn] Need at least 2 rows, got ", n)
  D2 <- as.matrix(stats::dist(mat, method = "euclidean"))^2
  diag(D2) <- Inf
  mean(apply(D2, 1, min))
}

build_gaussian_kernel <- function(rho2_base, scale, epsilon_floor) {
  rho2_scaled <- scale * rho2_base
  rho2_scaled <- max(rho2_scaled, epsilon_floor)
  sigma <- 1.0 / (2.0 * rho2_scaled)
  list(
    sigma = sigma,
    rho2_scaled = rho2_scaled,
    kernel_obj = kernlab::rbfdot(sigma = sigma)
  )
}

build_poly_kernel <- function(cfg) {
  kernlab::polydot(degree = cfg$degree, scale = cfg$gamma, offset = cfg$coef0)
}

resolve_kernel_ids <- function() {
  ids <- get0(
    "KERNEL_IDS", envir = .GlobalEnv,
    ifnotfound = c("PL1", "PL2", "PL3", "GA1", "GA2", "GA3")
  )
  as.character(ids)
}

#' Build governed kernels. Selection is KERNEL_IDS from config_dr.R.
build_all_kernels <- function(group, rho2_base, epsilon_floor, kernel_ids = NULL) {
  poly_rules <- POLY_RULES[[group]]
  kernels <- list()
  for (name in names(poly_rules)) {
    cfg <- poly_rules[[name]]
    kernels[[name]] <- list(
      short = cfg$short,
      kernel_obj = build_poly_kernel(cfg),
      family = "poly",
      sigma = NA
    )
  }
  for (name in names(GAUSSIAN_SCALES)) {
    ga_cfg <- GAUSSIAN_SCALES[[name]]
    ga <- build_gaussian_kernel(rho2_base, ga_cfg$scale, epsilon_floor)
    kernels[[name]] <- list(
      short = ga_cfg$short,
      kernel_obj = ga$kernel_obj,
      family = "rbf",
      sigma = ga$sigma
    )
  }
  ids <- kernel_ids
  if (is.null(ids)) ids <- resolve_kernel_ids()
  missing <- setdiff(ids, names(kernels))
  if (length(missing) > 0) {
    stop("Unknown KERNEL_IDS: ", paste(missing, collapse = ", "))
  }
  kernels[ids]
}
