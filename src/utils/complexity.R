# Author: Loi Ngo Thanh
# Task:
#   Convert an R gc() matrix into heap usage in MiB. Used by the runtime
#   and peak-memory benchmark.
#
# Reads:  none.
# Writes: none.

gc_heap_mib <- function(gc_matrix, stat = c("used", "max")) {
  stat <- match.arg(stat)
  mb_cols <- which(colnames(gc_matrix) == "(Mb)")
  if (length(mb_cols) < 1) stop("[gc_heap_mib] gc() matrix has no (Mb) column")
  col <- if (stat == "used") mb_cols[1] else mb_cols[length(mb_cols)]
  sum(gc_matrix[, col])
}
