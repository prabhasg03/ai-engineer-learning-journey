@echo off
setlocal
cd /d "%~dp0"

echo Stopping Sourceline windows and the database container...
taskkill /FI "WINDOWTITLE eq Sourceline API*" /F >nul 2>&1
taskkill /FI "WINDOWTITLE eq Sourceline Frontend*" /F >nul 2>&1

rem Also stop any orphaned uvicorn process bound to the demo port.
powershell -NoProfile -ExecutionPolicy Bypass -Command "Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }"

docker compose stop db >nul 2>&1

echo Done. The database volume is kept for the next run.
pause
