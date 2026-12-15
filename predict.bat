@echo off
rem Command-line inference without the dashboard, e.g.  predict.bat predict --image photo.png
rem                                                     predict.bat models
setlocal
cd /d "%~dp0"
set "PY=python"
if exist ".venv-app\Scripts\python.exe" set "PY=.venv-app\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if "%~1"=="" ( "%PY%" -m shapevision_ai predict ) else ( "%PY%" -m shapevision_ai %* )
