@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%~dp0src"

echo ============================================================
echo  Sourceline - development mode (hot reload)
echo ============================================================
echo.

if not exist ".env" (
  copy /y ".env.example" ".env" >nul
  echo Created .env from .env.example.
)

docker info >nul 2>&1
if errorlevel 1 (
  echo Docker Desktop is not running. Start it and retry.
  pause
  exit /b 1
)

echo Starting PostgreSQL and applying migrations...
docker compose up -d db
if errorlevel 1 goto :fail
powershell -NoProfile -ExecutionPolicy Bypass -Command "$deadline=(Get-Date).AddSeconds(90); while((Get-Date) -lt $deadline){ docker compose exec -T db pg_isready -U sourceline -d sourceline *> $null; if($LASTEXITCODE -eq 0){ exit 0 }; Start-Sleep -Seconds 2 }; exit 1"
if errorlevel 1 goto :fail
python -m sourceline.migrate
if errorlevel 1 goto :fail
python -m sourceline.ingest --scope changed --prune
if errorlevel 1 goto :fail

echo Starting the API with --reload and the Vite dev server...
start "Sourceline API" "%~dp0serve_local.bat" reload
start "Sourceline Frontend" "%~dp0serve_frontend.bat"
timeout /t 5 >nul
start "" http://127.0.0.1:5173/

echo.
echo API:      http://127.0.0.1:8000/docs
echo Frontend: http://127.0.0.1:5173/   (proxies /v1 to the API)
echo Stop with stop_local.bat
echo.
pause
exit /b 0

:fail
echo.
echo Development startup failed. Read the messages above.
pause
exit /b 1
