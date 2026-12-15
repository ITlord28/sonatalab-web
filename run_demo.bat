@echo off
setlocal
set SCRIPT_DIR=%~dp0
set VENV_DIR=%SCRIPT_DIR%.venv
set VENV_PY=%VENV_DIR%\Scripts\python.exe

if not exist "%VENV_PY%" (
    echo Lan dau chay: dang tao moi truong Python ^(.venv^) va cai thu vien...
    python -m venv "%VENV_DIR%"
    "%VENV_DIR%\Scripts\pip.exe" install --upgrade pip -q
    "%VENV_DIR%\Scripts\pip.exe" install -r "%SCRIPT_DIR%backend\requirements.txt"
)

if exist "%SCRIPT_DIR%backend\weights\council_v21\manifest.json" (
    "%VENV_PY%" "%SCRIPT_DIR%backend\scripts\download_weights.py" --quiet
)

if "%PORT%"=="" set PORT=8010
echo ================================================================
echo  SonataLab Demo dang chay tai: http://127.0.0.1:%PORT%
echo  Nhan Ctrl+C de dung.
echo ================================================================
cd /d "%SCRIPT_DIR%backend"
"%VENV_PY%" -m uvicorn app.main:app --host 127.0.0.1 --port %PORT%
