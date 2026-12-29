@echo off
setlocal EnableExtensions
cd /d "%~dp0\.."

echo src-cs-vn30 root: %CD%

where Rscript >nul 2>&1
if errorlevel 1 (
  echo Rscript not found. Install R 4.5.1 first.
  exit /b 1
)

echo == R: install renv if needed ==
Rscript -e "if (!requireNamespace('renv', quietly=TRUE)) install.packages('renv', repos='https://cloud.r-project.org')"

echo == R: restore renv.lock ==
Rscript -e "renv::restore(project=normalizePath('.'), prompt=FALSE)"

where py >nul 2>&1
if errorlevel 1 (
  echo Python launcher py not found. Install Python 3.12.6 first.
  exit /b 1
)

echo == Python: create .venv and install requirements.txt ==
py -3.12 -m venv .venv
if errorlevel 1 (
  echo Failed to create venv with Python 3.12.
  exit /b 1
)
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r env\requirements.txt

echo == Verify ==
set RETICULATE_PYTHON=%CD%\.venv\Scripts\python.exe
Rscript env\check_env.R

echo.
echo Activate for a shell session:
echo   set RETICULATE_PYTHON=%CD%\.venv\Scripts\python.exe
echo Then run the pipeline from the repository root.
endlocal
