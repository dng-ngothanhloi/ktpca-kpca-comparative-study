# Author: Loi Ngo Thanh
# Task:
#   Shared helpers for the KPCA and KTPCA runners: rho^2 metadata records
#   and the polynomial gamma used in kernel_meta.json.
#
# Reads:  none.
# Writes: none.

make_rho2_record <- function(prep, method, rho2_raw, rho2_base,
                             epsilon_floor_applied) {
  list(
    dataset = prep$id,
    method = method,
    rho2_expected = rho2_base,
    rho2_raw = rho2_raw,
    epsilon_floor_applied = epsilon_floor_applied,
    rho2_estimator = RHO2_ESTIMATOR,
    sigma_GA1 = 1.0 / (2.0 * GAUSSIAN_SCALES$GA1$scale * rho2_base),
    sigma_GA2 = 1.0 / (2.0 * GAUSSIAN_SCALES$GA2$scale * rho2_base),
    sigma_GA3 = 1.0 / (2.0 * GAUSSIAN_SCALES$GA3$scale * rho2_base),
    m_train = prep$train_size,
    n_features = prep$p,
    scaling = prep$scaling
  )
}

poly_gamma <- function(group, kernel_id, kernel) {
  if (identical(kernel$family, "rbf")) kernel$sigma else POLY_RULES[[group]][[kernel_id]]$gamma
}
