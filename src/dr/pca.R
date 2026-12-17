#' Column-centered SVD. Eigenvalues are S^2, scores are X_c V.
#' Matches src/dr/dr.py::_fit_pca and r-src/run_pca_pipeline.R.
fit_pca <- function(X_train_scaled, X_test_scaled) {
  mu <- colMeans(X_train_scaled)
  Xc <- sweep(X_train_scaled, 2, mu, "-")
  rank_max <- min(nrow(Xc), ncol(Xc))
  sv <- svd(Xc, nu = rank_max, nv = rank_max)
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
