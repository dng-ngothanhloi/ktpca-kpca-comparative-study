# Author: Loi Ngo Thanh
# Task:
#   Convert an eigenvalue spectrum into CER, select d at each CER
#   threshold, and assemble spectrum audit fields written later by the
#   experiment runners.
#
# Algorithm libraries:
#   None beyond base R arithmetic (sum, cumsum, which). This file does
#   not call svd, eigen, or kernlab. The spectrum is produced by
#   dr/pca.R (base::svd), dr/kpca.R (base::eigen), or dr/ktpca.R
#   (base::eigen).
#
# Cumulative eigenvalue ratio (CER), paper formula (1):
#   CER(d) = sum_{i=1}^{d} lambda_i / sum_{i=1}^{n} lambda_i
# d is the smallest index whose CER reaches the threshold.
# Under PL1, KPCA and KTPCA recover the PCA spectrum, so CER coincides
# with the cumulative explained-variance ratio of PCA.
#
# Reads:  none.
# Writes: none.

compute_cer <- function(eigvals) {
  eigvals_pos <- eigvals[eigvals > 0]
  if (length(eigvals_pos) == 0) {
    return(list(eigvals_pos = numeric(0), cer = numeric(0), total = 0))
  }
  total <- sum(eigvals_pos)
  cer <- cumsum(eigvals_pos) / total
  list(eigvals_pos = eigvals_pos, cer = cer, total = total)
}

find_d_at_tau <- function(cer, tau) {
  idx <- which(cer >= tau)
  if (length(idx) == 0) return(length(cer))
  idx[1]
}

tau_key <- function(tau) sprintf("%.2f", tau)

build_cer_to_d <- function(cer, tau_list) {
  out <- list()
  for (tau in tau_list) {
    out[[tau_key(tau)]] <- find_d_at_tau(cer, tau)
  }
  out
}

build_cer_at_tau <- function(eigvals_stored, tau_list,
                             eigvals_full = NULL, trace_full = NULL) {
  stored <- compute_cer(eigvals_stored)
  pos_full <- if (!is.null(eigvals_full)) eigvals_full[eigvals_full > 0] else numeric(0)
  sum_full_pos <- if (length(pos_full) > 0) sum(pos_full) else NA_real_
  tr <- if (!is.null(trace_full) && length(trace_full) == 1) as.numeric(trace_full) else NA_real_
  out <- list()
  for (tau in tau_list) {
    d <- find_d_at_tau(stored$cer, tau)
    sum_d <- if (d > 0 && length(stored$eigvals_pos) >= d) {
      sum(stored$eigvals_pos[seq_len(d)])
    } else {
      0
    }
    out[[tau_key(tau)]] <- list(
      d = as.integer(d),
      cer_threshold = tau,
      cer_actual_stored = if (d > 0 && length(stored$cer) >= d) stored$cer[d] else NA_real_,
      cer_actual_full_positive = if (is.finite(sum_full_pos) && sum_full_pos > 0) {
        sum_d / sum_full_pos
      } else {
        NA_real_
      },
      cer_actual_full_trace = if (is.finite(tr) && tr > 0) sum_d / tr else NA_real_
    )
  }
  out
}

spectrum_audit_fields <- function(eigvals_stored, eigenvalue_scale,
                                  reference_trace = NULL) {
  pos <- eigvals_stored[eigvals_stored > 0]
  stored_sum <- if (length(pos) > 0) sum(pos) else 0
  coverage <- if (!is.null(reference_trace) && is.finite(reference_trace) &&
                    reference_trace > 0) {
    stored_sum / reference_trace
  } else {
    NA_real_
  }
  list(
    n_eigen_stored = as.integer(length(pos)),
    cer_denominator = "stored_eigenvalue_sum",
    stored_eigen_sum = stored_sum,
    eigenvalue_scale = eigenvalue_scale,
    kernel_trace_coverage = coverage
  )
}

d_at_max_cer_from_map <- function(cer_map) {
  vals <- unlist(cer_map, use.names = FALSE)
  if (is.null(vals) || length(vals) == 0) return(0L)
  as.integer(max(vals))
}

select_d_from_spectrum <- function(eigvals_stored, tau_list,
                                   eigvals_full = NULL, trace_full = NULL) {
  cer_result <- compute_cer(eigvals_stored)
  cer_map <- build_cer_to_d(cer_result$cer, tau_list)
  cer_at_tau <- build_cer_at_tau(
    eigvals_stored, tau_list,
    eigvals_full = eigvals_full,
    trace_full = trace_full
  )
  list(
    cer_result = cer_result,
    cer_map = cer_map,
    cer_at_tau = cer_at_tau,
    d_max = d_at_max_cer_from_map(cer_map)
  )
}
