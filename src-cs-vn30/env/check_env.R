# Author: Thanh Do Van
# Compare the current R/Python session with src-cs-vn30/env locks.
# Does not install packages and does not train LSTM.

cs_env_dir <- local({
  args <- commandArgs(trailingOnly = FALSE)
  f <- grep("^--file=", args, value = TRUE)
  if (length(f)) return(dirname(normalizePath(sub("^--file=", "", f[[1]]))))
  if (file.exists("src-cs-vn30/env/r-packages.txt")) {
    return(normalizePath("src-cs-vn30/env"))
  }
  if (file.exists("env/r-packages.txt")) return(normalizePath("env"))
  stop("Cannot locate src-cs-vn30/env")
})

# Activate the locked baseline stack when renv/library or .venv is present,
# then report whether the session matches r-packages.txt / requirements.txt.
cs_activate_baseline_env <- file.path(dirname(cs_env_dir), "env", "activate.R")
if (file.exists(cs_activate_baseline_env)) {
  source(cs_activate_baseline_env, local = FALSE)
}

read_r_lock <- function(path) {
  lines <- readLines(path, warn = FALSE)
  lines <- trimws(lines)
  lines <- lines[nzchar(lines) & !startsWith(lines, "#")]
  parts <- strsplit(lines, "[[:space:]]+")
  stats::setNames(
    vapply(parts, function(p) p[[2]], character(1)),
    vapply(parts, function(p) p[[1]], character(1))
  )
}

read_py_lock <- function(path) {
  lines <- readLines(path, warn = FALSE)
  lines <- trimws(lines)
  lines <- lines[nzchar(lines) & !startsWith(lines, "#")]
  parts <- strsplit(lines, "==", fixed = TRUE)
  stats::setNames(
    vapply(parts, function(p) p[[2]], character(1)),
    vapply(parts, function(p) p[[1]], character(1))
  )
}

r_lock <- read_r_lock(file.path(cs_env_dir, "r-packages.txt"))
py_lock <- read_py_lock(file.path(cs_env_dir, "requirements.txt"))

pkg_version <- function(pkg) {
  if (!requireNamespace(pkg, quietly = TRUE)) return("MISSING")
  as.character(utils::packageVersion(pkg))
}

cat("Locked environment check for src-cs-vn30\n")
cat("R.version.string:", R.version.string, "\n")
cat("Platform:", R.version$platform, "\n")
cat("R library:", .libPaths()[[1]], "\n")
cat("renv.lock:", file.exists(file.path(dirname(cs_env_dir), "renv.lock")), "\n")
cat("RETICULATE_PYTHON:", Sys.getenv("RETICULATE_PYTHON", unset = ""), "\n\n")

cat(sprintf("%-12s %-12s %-12s %s\n", "Item", "Locked", "Installed", "Status"))
r_ok <- TRUE
r_ver <- as.character(getRversion())
r_status <- if (identical(r_ver, r_lock[["R"]])) "OK" else "MISMATCH"
if (!identical(r_status, "OK")) r_ok <- FALSE
cat(sprintf("%-12s %-12s %-12s %s\n", "R", r_lock[["R"]], r_ver, r_status))

for (pkg in setdiff(names(r_lock), "R")) {
  inst <- pkg_version(pkg)
  status <- if (identical(inst, r_lock[[pkg]])) "OK" else if (identical(inst, "MISSING")) "MISSING" else "MISMATCH"
  if (!identical(status, "OK")) r_ok <- FALSE
  cat(sprintf("%-12s %-12s %-12s %s\n", pkg, r_lock[[pkg]], inst, status))
}

py_vals <- c(python = NA_character_, tensorflow = NA_character_, keras = NA_character_, numpy = NA_character_)
py_exe <- Sys.getenv("RETICULATE_PYTHON", unset = "")
if (!nzchar(py_exe)) {
  venv_py <- if (.Platform$OS.type == "windows") {
    file.path(dirname(cs_env_dir), ".venv", "Scripts", "python.exe")
  } else {
    file.path(dirname(cs_env_dir), ".venv", "bin", "python")
  }
  if (file.exists(venv_py)) {
    py_exe <- venv_py
  } else {
    py_exe <- Sys.which("python3")
    if (!nzchar(py_exe)) py_exe <- Sys.which("python")
  }
}
if (nzchar(py_exe) && file.exists(py_exe)) {
  py_vals[["python"]] <- tryCatch(
    {
      out <- system2(py_exe, c("-c", shQuote("import sys; print(sys.version.split()[0])")), stdout = TRUE, stderr = FALSE)
      out[[length(out)]]
    },
    error = function(e) "MISSING"
  )
  for (mod in c("tensorflow", "keras", "numpy")) {
    py_vals[[mod]] <- tryCatch(
      {
        out <- system2(
          py_exe,
          c("-c", shQuote(sprintf("import %s; print(%s.__version__)", mod, mod))),
          stdout = TRUE, stderr = FALSE
        )
        out[[length(out)]]
      },
      error = function(e) "MISSING"
    )
  }
}

cat("\nPython executable:", py_exe, "\n")
# Recommended Python is a comment in requirements.txt; report it without treating OS as a lock.
cat(sprintf("%-12s %-12s %-12s %s\n", "python", "3.12.6", py_vals[["python"]],
            if (identical(py_vals[["python"]], "3.12.6")) "OK" else "MISMATCH"))
for (mod in names(py_lock)) {
  inst <- py_vals[[mod]]
  if (is.na(inst) || !nzchar(inst)) inst <- "MISSING"
  status <- if (identical(inst, py_lock[[mod]])) "OK" else if (identical(inst, "MISSING")) "MISSING" else "MISMATCH"
  cat(sprintf("%-12s %-12s %-12s %s\n", mod, py_lock[[mod]], inst, status))
}

cat("\nOS is a recommendation only. See comments in r-packages.txt.\n")
if (r_ok) {
  cat("R package lock: OK\n")
} else {
  cat("R package lock: not matched. The pipeline uses the libraries currently installed on this machine.\n")
}
