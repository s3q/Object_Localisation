@echo off
rem ShapeVision AI dashboard launcher (Windows). Double-click, or run from a command prompt.
rem First run: creates .venv-app and installs requirements-app.txt (needs internet once, or a local wheel folder).
rem Later runs: start offline. The dashboard opens at http://localhost:8501 and only listens on this computer.
setlocal
cd /d "%~dp0"
set "PY="
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -c "import streamlit, plotly, onnxruntime, PIL" >nul 2>&1 && set "PY=.venv\Scripts\python.exe"
)
if not defined PY if exist ".venv-app\Scripts\python.exe" set "PY=.venv-app\Scripts\python.exe"
if not defined PY (
  echo Creating the dashboard environment in .venv-app ...
  py -3 -m venv .venv-app 2>nul || python -m venv .venv-app
  if not exist ".venv-app\Scripts\python.exe" (
    echo Python 3.10 or newer is needed: https://www.python.org/downloads/
    pause
    exit /b 1
  )
  if exist "wheels\" (
    ".venv-app\Scripts\python.exe" -m pip install --no-index --find-links wheels -r requirements-app.txt
  ) else (
    ".venv-app\Scripts\python.exe" -m pip install -r requirements-app.txt
  )
  set "PY=.venv-app\Scripts\python.exe"
)
echo Starting ShapeVision AI with %PY% ...
"%PY%" -m streamlit run dashboard\app.py --server.address localhost --browser.gatherUsageStats false
if errorlevel 1 pause
