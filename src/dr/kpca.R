# Author: Loi Ngo Thanh
# Task:
#   Fit KPCA on observations (rows): build the m x m kernel, double-center
#   it as HKH, solve the dense eigenproblem, and project train and test
#   scores. SPECTRUM_POLICY decides how many components are stored.
#
# Algorithm libraries:
#   Calls use package::function.
#   kernlab::kernelMatrix
#                 observation-space Gram matrix K(x_i, x_j).
#                 Package is installed separately and attached by
#                 load_r_modules.R via library(kernlab).
#   base::eigen   dense symmetric eigenproblem of Kc / m (LAPACK).
#                 No library() call is required; base is always loaded.
#
# Reads:  none.
# Writes: none.

center_kernel_matrix <- function(km) {
  m <- nrow(km)
  t(t(km - colSums(km) / m) - rowSums(km) / m) + sum(km) / m^2
}

kpca_component_count <- function(m, p, n_eigen = m, policy = SPECTRUM_POLICY) {
  if (identical(policy, "full_spectrum")) {
    return(as.integer(n_eigen))
  }
  if (identical(policy, "bounded_by_features")) {
    return(as.integer(min(m - 1L, p)))
  }
  stop(
    "SPECTRUM_POLICY must be \"full_spectrum\" or \"bounded_by_features\", got ",
    policy
  )
}

kpca_scores_from_eigen <- function(kc, eig, features) {
  vals <- eig$values[seq_len(features)]
  vecs <- eig$vectors[, seq_len(features), drop = FALSE]
  pcv <- t(t(vecs) / sqrt(vals))
  list(pcv = pcv, rotated = kc %*% pcv, eig_kept = vals)
}

kpca_project_test <- function(knc, ka, pcv) {
  m <- nrow(ka)
  n <- nrow(knc)
  centered <- t(t(knc - rowSums(knc) / m) - rowSums(ka) / m) + sum(ka) / (m * n)
  centered %*% pcv
}

kernlab_eig_to_centered_kernel <- function(eigvals, m) {
  as.numeric(eigvals) * as.numeric(m)
}

kpca_full_spectrum_audit <- function(X, kernel_obj, m) {
  if (m > NYSTROM_THRESHOLD_M_REF) {
    return(list(
      eigvals_full = NULL,
      trace_centered_kernel = NA_real_,
      full_spectrum_audit = FALSE
    ))
  }
  km <- kernlab::kernelMatrix(kernel_obj, X)
  kc <- center_kernel_matrix(km)
  vals_over_m <- base::eigen(kc / m, symmetric = TRUE, only.values = TRUE)$values
  eigvals_full <- sort(as.numeric(vals_over_m) * m, decreasing = TRUE)
  list(
    eigvals_full = eigvals_full,
    trace_centered_kernel = sum(diag(kc)),
    full_spectrum_audit = TRUE
  )
}

#' Observation-space kernel + eigen(Kc/m). Projection is separate.
fit_kpca_kernel_eigen <- function(X_train_scaled, kernel_obj) {
  m_train <- nrow(X_train_scaled)
  km <- kernlab::kernelMatrix(kernel_obj, X_train_scaled)
  kc <- center_kernel_matrix(km)
  list(
    km = km,
    kc = kc,
    eig = base::eigen(kc / m_train, symmetric = TRUE),
    m_train = m_train
  )
}

project_kpca <- function(packed, X_train_scaled, X_test_scaled, kernel_obj, K_max) {
  scores <- kpca_scores_from_eigen(packed$kc, packed$eig, K_max)
  knc <- kernlab::kernelMatrix(kernel_obj, X_test_scaled, X_train_scaled)
  Z_test <- kpca_project_test(knc, packed$km, scores$pcv)
  eigvals_stored <- kernlab_eig_to_centered_kernel(scores$eig_kept, packed$m_train)
  list(
    Z_train = scores$rotated,
    Z_test = Z_test,
    eigvals_stored = eigvals_stored
  )
}
