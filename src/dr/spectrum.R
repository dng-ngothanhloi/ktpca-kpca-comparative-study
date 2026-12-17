compute_cev <- function(eigvals) {
  eigvals_pos <- eigvals[eigvals > 0]
  if (length(eigvals_pos) == 0) {
    return(list(eigvals_pos = numeric(0), cev = numeric(0), total = 0))
  }
  total <- sum(eigvals_pos)
  cev <- cumsum(eigvals_pos) / total
  list(eigvals_pos = eigvals_pos, cev = cev, total = total)
}

find_d_at_tau <- function(cev, tau) {
  idx <- which(cev >= tau)
  if (length(idx) == 0) return(length(cev))
  idx[1]
}

tau_key <- function(tau) sprintf("%.2f", tau)

build_cpv_to_d <- function(cev, tau_list) {
  out <- list()
  for (tau in tau_list) {
    out[[tau_key(tau)]] <- find_d_at_tau(cev, tau)
  }
  out
}

build_cev_at_tau <- function(eigvals_stored, tau_list,
                             eigvals_full = NULL, trace_full = NULL) {
  stored <- compute_cev(eigvals_stored)
  pos_full <- if (!is.null(eigvals_full)) eigvals_full[eigvals_full > 0] else numeric(0)
  sum_full_pos <- if (length(pos_full) > 0) sum(pos_full) else NA_real_
  tr <- if (!is.null(trace_full) && length(trace_full) == 1) as.numeric(trace_full) else NA_real_
  out <- list()
  for (tau in tau_list) {
    d <- find_d_at_tau(stored$cev, tau)
    sum_d <- if (d > 0 && length(stored$eigvals_pos) >= d) {
      sum(stored$eigvals_pos[seq_len(d)])
    } else {
      0
    }
    out[[tau_key(tau)]] <- list(
      d = as.integer(d),
      cev_threshold = tau,
      cev_actual_stored = if (d > 0 && length(stored$cev) >= d) stored$cev[d] else NA_real_,
      cev_actual_full_positive = if (is.finite(sum_full_pos) && sum_full_pos > 0) {
        sum_d / sum_full_pos
      } else {
        NA_real_
      },
      cev_actual_full_trace = if (is.finite(tr) && tr > 0) sum_d / tr else NA_real_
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
    cpv_denominator = "stored_eigenvalue_sum",
    stored_eigen_sum = stored_sum,
    eigenvalue_scale = eigenvalue_scale,
    kernel_trace_coverage = coverage
  )
}

d_at_max_cpv_from_map <- function(cpv_map) {
  vals <- unlist(cpv_map, use.names = FALSE)
  if (is.null(vals) || length(vals) == 0) return(0L)
  as.integer(max(vals))
}

select_d_from_spectrum <- function(eigvals_stored, tau_list,
                                   eigvals_full = NULL, trace_full = NULL) {
  cev_result <- compute_cev(eigvals_stored)
  cpv_map <- build_cpv_to_d(cev_result$cev, tau_list)
  cev_at_tau <- build_cev_at_tau(
    eigvals_stored, tau_list,
    eigvals_full = eigvals_full,
    trace_full = trace_full
  )
  list(
    cev_result = cev_result,
    cpv_map = cpv_map,
    cev_at_tau = cev_at_tau,
    d_max = d_at_max_cpv_from_map(cpv_map)
  )
}
