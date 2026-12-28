# Author: Loi Ngo Thanh
# Task:
#   Fit KTPCA on variables (columns): build the uncentered n x n Gram
#   matrix, solve the dense eigenproblem, and project scores
#   Omega = X_c E on train and test.
#
# Algorithm libraries:
#   Calls use package::function.
#   kernlab::kernelMatrix
#                 variable-space Gram matrix K(x_:j, x_:k) on t(X_c).
#                 Package is installed separately and attached by
#                 load_r_modules.R via library(kernlab).
#   base::eigen   dense symmetric eigenproblem of the uncentered n x n
#                 kernel (LAPACK). No library() call is required.
#
# Reads:  none.
# Writes: none.
#
#' Variable-space Gram (n x n), uncentered, then dense eigen.
fit_ktpca_kernel_eigen <- function(X_c_train, kernel_obj) {
  K <- kernlab::kernelMatrix(kernel_obj, t(X_c_train))
  list(K = K, eig = base::eigen(K, symmetric = TRUE), trace_kernel = sum(diag(K)))
}

project_ktpca <- function(packed, X_c_train, X_c_test) {
  eigvals_all <- as.numeric(packed$eig$values)
  n_pos <- sum(eigvals_all > 0)
  if (n_pos < 1) {
    return(list(
      Z_train = matrix(0, nrow = nrow(X_c_train), ncol = 0),
      Z_test = matrix(0, nrow = nrow(X_c_test), ncol = 0),
      eigvals = eigvals_all,
      n_pos = 0L,
      V = NULL
    ))
  }
  V_full <- packed$eig$vectors[, seq_len(n_pos), drop = FALSE]
  list(
    Z_train = X_c_train %*% V_full,
    Z_test = X_c_test %*% V_full,
    eigvals = eigvals_all,
    n_pos = as.integer(n_pos),
    V = V_full
  )
}
