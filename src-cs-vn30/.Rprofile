# Interactive sessions started inside src-cs-vn30 load the locked baseline
# stack when renv/library or .venv is present. The orchestrator does the
# same through config_cs.R.
if (file.exists("env/activate.R")) {
  source("env/activate.R")
} else if (file.exists("src-cs-vn30/env/activate.R")) {
  source("src-cs-vn30/env/activate.R")
}
