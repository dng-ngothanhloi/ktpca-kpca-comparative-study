# Author: Thanh Do Van
# Activate the src-cs-vn30 baseline library stack when it is present:
#   renv/library  locked R packages from renv.lock
#   .venv         locked Python 3.12.6 / TensorFlow 2.21.0 / Keras 3.15.1
# Safe to source from the project root. Does not install packages.
# If the isolated library or venv is absent, the host libraries stay in use.

cs_env_src_dir <- local({
  if (exists("SRC_DIR", inherits = TRUE) &&
      is.character(SRC_DIR) && length(SRC_DIR) == 1L &&
      file.exists(file.path(SRC_DIR, "config_cs.R"))) {
    return(normalizePath(SRC_DIR))
  }
  args <- commandArgs(trailingOnly = FALSE)
  f <- grep("^--file=", args, value = TRUE)
  if (length(f)) {
    d <- dirname(normalizePath(sub("^--file=", "", f[[1]])))
    if (basename(d) == "env") d <- dirname(d)
    if (file.exists(file.path(d, "config_cs.R"))) return(d)
  }
  if (file.exists("src-cs-vn30/config_cs.R")) {
    return(normalizePath("src-cs-vn30"))
  }
  if (file.exists("config_cs.R")) return(normalizePath("."))
  stop("Cannot locate src-cs-vn30 for environment activation")
})

cs_renv_activate <- file.path(cs_env_src_dir, "renv", "activate.R")
cs_renv_library <- file.path(cs_env_src_dir, "renv", "library")
if (file.exists(cs_renv_activate) && dir.exists(cs_renv_library)) {
  Sys.setenv(RENV_PROJECT = cs_env_src_dir)
  source(cs_renv_activate, local = FALSE)
}

# Keep the venv interpreter path. Do not normalizePath() it: that would
# follow the python symlink to the base uv/Homebrew interpreter, which
# does not contain the locked TensorFlow wheels.
cs_venv_dir <- file.path(cs_env_src_dir, ".venv")
cs_venv_python <- if (.Platform$OS.type == "windows") {
  file.path(cs_venv_dir, "Scripts", "python.exe")
} else {
  file.path(cs_venv_dir, "bin", "python")
}
if (file.exists(cs_venv_python)) {
  Sys.setenv(RETICULATE_PYTHON = cs_venv_python)
}

CS_ENV_ACTIVATED <- TRUE

invisible(list(
  src = cs_env_src_dir,
  python = Sys.getenv("RETICULATE_PYTHON", unset = ""),
  libPaths = .libPaths()
))
