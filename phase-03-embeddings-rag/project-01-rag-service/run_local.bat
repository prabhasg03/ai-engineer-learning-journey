@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%~dp0src"

echo ============================================================
echo  Sourceline - local one-command demo
echo ============================================================
echo.

echo Preparing .env...
if not exist ".env" (
  copy /y ".env.example" ".env" >nul
  echo Created .env from .env.example. The offline demo needs no API key.
)

echo [1/7] Checking Docker...
docker info >nul 2>&1
if errorlevel 1 (
  echo.
  echo Docker Desktop is not running or not reachable.
  echo Start Docker Desktop, wait for "Engine running", then run this file again.
  echo.
  pause
  exit /b 1
)

echo [2/7] Checking Python dependencies...
python -c "import fastapi, psycopg, tiktoken, sourceline" >nul 2>&1
if errorlevel 1 (
  echo Python packages are missing; installing the project and dev extras...
  python -m pip install -e ".[dev]"
  if errorlevel 1 goto :fail
)

echo [3/7] Starting PostgreSQL (pgvector) on port 55432...
docker compose up -d db
if errorlevel 1 goto :fail

echo [4/7] Waiting for PostgreSQL to accept connections...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$deadline=(Get-Date).AddSeconds(90); while((Get-Date) -lt $deadline){ docker compose exec -T db pg_isready -U sourceline -d sourceline *> $null; if($LASTEXITCODE -eq 0){ exit 0 }; Start-Sleep -Seconds 2 }; exit 1"
if errorlevel 1 (
  echo PostgreSQL did not become ready in time.
  goto :fail
)

echo [5/7] Applying migrations...
python -m sourceline.migrate
if errorlevel 1 goto :fail

echo [6/7] Building the React frontend into static\...
if not exist "frontend\node_modules" (
  pushd frontend
  call npm install
  if errorlevel 1 (
    popd
    goto :fail
  )
  popd
)
pushd frontend
call npm run build
if errorlevel 1 (
  popd
  goto :fail
)
popd

echo [7/7] Ingesting the corpus (idempotent)...
python -m sourceline.ingest --scope changed --prune
if errorlevel 1 goto :fail

echo.
echo Starting the API at http://127.0.0.1:8000/ ...
start "Sourceline API" "%~dp0serve_local.bat"
timeout /t 4 >nul
start "" http://127.0.0.1:8000/

echo.
echo ============================================================
echo  Sourceline is running.
echo  UI:   http://127.0.0.1:8000/
echo  Docs: http://127.0.0.1:8000/docs
echo  Stop: stop_local.bat
echo ============================================================
echo.
pause
exit /b 0

:fail
echo.
echo Startup failed. Read the messages above, fix the problem, and retry.
echo If Docker is freshly installed, make sure Docker Desktop is fully started.
echo.
pause
exit /b 1
