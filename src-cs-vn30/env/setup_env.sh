#!/usr/bin/env bash
# Recreate the Thanh Do Van VN30 library stack on macOS or Linux.
# The declared experimental OS remains Windows. Package versions are locked.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "src-cs-vn30 root: $ROOT"

if ! command -v Rscript >/dev/null 2>&1; then
  echo "Rscript not found. Install R 4.5.1 first." >&2
  exit 1
fi

R_VER="$(Rscript -e 'cat(as.character(getRversion()))')"
if [[ "$R_VER" != "4.5.1" ]]; then
  echo "Warning: locked R is 4.5.1; this machine has $R_VER" >&2
fi

echo "== R: install renv if needed =="
Rscript -e 'if (!requireNamespace("renv", quietly=TRUE)) install.packages("renv", repos="https://cloud.r-project.org")'

echo "== R: restore renv.lock =="
Rscript -e 'renv::restore(project=normalizePath("."), prompt=FALSE)'

PY_BIN=""
if command -v uv >/dev/null 2>&1; then
  echo "== Python: install 3.12.6 via uv =="
  uv python install 3.12.6
  PY_BIN="$(uv python find 3.12.6)"
elif command -v python3.12 >/dev/null 2>&1; then
  PY_BIN="$(command -v python3.12)"
else
  echo "Need uv or python3.12 to create the locked venv." >&2
  exit 1
fi

echo "Using Python: $PY_BIN"
"$PY_BIN" -c 'import sys; print(sys.version)'

echo "== Python: create .venv and install requirements.txt =="
"$PY_BIN" -m venv "$ROOT/.venv"
"$ROOT/.venv/bin/python" -m pip install --upgrade pip
"$ROOT/.venv/bin/python" -m pip install -r "$ROOT/env/requirements.txt"

echo "== Verify =="
RETICULATE_PYTHON="$ROOT/.venv/bin/python" Rscript "$ROOT/env/check_env.R"

echo
echo "Activate for a shell session:"
echo "  export RETICULATE_PYTHON=\"$ROOT/.venv/bin/python\""
echo "  Rscript -e 'source(\"env/activate.R\")'"
echo "Then run the pipeline from the repository root."
