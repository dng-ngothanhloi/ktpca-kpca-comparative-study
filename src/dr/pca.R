# Author: Loi Ngo Thanh
# Task:
#   Fit linear PCA on the train-scaled matrix by column-centered SVD.
#   Eigenvalues are S^2. Scores are X_c V on train and test.
#   Matches src/dr/dr.py::_fit_pca and r-src/run_pca_pipeline.R.
#
# Algorithm libraries:
#   The solver is named here as
#   package::function so the algorithm source is visible in this file.
#   base::svd     dense SVD of the column-centered train matrix (LAPACK).
#                 No library() call is required; base is always loaded.
#
# Reads:  none.
# Writes: none.
#
#' Column-centered SVD. Eigenvalues are S^2, scores are X_c V.
#' Matches src/dr/dr.py::_fit_pca and r-src/run_pca_pipeline.R.
fit_pca <- function(X_train_scaled, X_test_scaled) {
  mu <- colMeans(X_train_scaled)
  Xc <- sweep(X_train_scaled, 2, mu, "-")
  rank_max <- min(nrow(Xc), ncol(Xc))
  sv <- base::svd(Xc, nu = rank_max, nv = rank_max)
  singular <- as.numeric(sv$d)
  eigvals_all <- singular^2
  V_full <- sv$v
  X_test_c <- sweep(X_test_scaled, 2, mu, "-")
  list(
    mu = mu,
    eigvals = eigvals_all,
    V = V_full,
    Z_train = Xc %*% V_full,
    Z_test = X_test_c %*% V_full
  )
}
