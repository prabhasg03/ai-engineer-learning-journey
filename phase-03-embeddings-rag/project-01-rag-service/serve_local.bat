@echo off
rem Internal helper: run the API in its own titled window.
rem Pass "reload" to enable uvicorn hot reload.
title Sourceline API
cd /d "%~dp0"
set "PYTHONPATH=%~dp0src"
set "SOURCELINE_PROVIDER_MODE=local"
set "RELOAD_FLAG="
if /I "%~1"=="reload" set "RELOAD_FLAG=--reload"
python -m uvicorn sourceline.main:app --host 127.0.0.1 --port 8000 %RELOAD_FLAG%
echo.
echo The API process exited. Press any key to close this window.
pause >nul
