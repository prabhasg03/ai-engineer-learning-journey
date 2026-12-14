@echo off
rem Internal helper: run the Vite dev server in its own titled window.
title Sourceline Frontend
cd /d "%~dp0frontend"
if not exist node_modules (
  call npm install
)
call npm run dev
echo.
echo The frontend dev server exited. Press any key to close this window.
pause >nul
