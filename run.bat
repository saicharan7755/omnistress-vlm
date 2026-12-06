@echo off
REM ============================================================================
REM OmniStress-VLM — one-click setup & launch (Windows)
REM
REM   run.bat            create venv, install pinned deps, launch Streamlit
REM   run.bat --seed     additionally pre-bake the 25-task demo cache
REM   run.bat --no-run   setup only
REM ============================================================================
setlocal enabledelayedexpansion
cd /d "%~dp0"

set PY=python
set VENV=.venv

echo ==^> OmniStress-VLM setup

REM ---- 1 · Python -----------------------------------------------------------
where %PY% >nul 2>nul
if errorlevel 1 (
    echo ERROR: python not found. Install Python 3.11+ and re-run.
    exit /b 1
)
%PY% -c "import sys; assert sys.version_info >= (3,10); print('    python', sys.version.split()[0], 'OK')"

REM ---- 2 · virtualenv -------------------------------------------------------
if not exist "%VENV%\Scripts\python.exe" (
    echo ==^> creating virtualenv (%VENV%)
    %PY% -m venv %VENV%
)
call "%VENV%\Scripts\activate.bat"
echo ==^> installing pinned dependencies
python -m pip install --upgrade pip >nul
pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: dependency install failed.
    exit /b 1
)

REM ---- 3 · .env check -------------------------------------------------------
if not exist .env (
    copy .env.example .env >nul
    echo ==^> created .env from .env.example ^(API keys optional - demo mode
    echo     runs fully offline without them^)
) else (
    echo ==^> .env found OK
)

REM ---- 4 · optional: pre-bake demo cache ------------------------------------
if "%~1"=="--seed" (
    echo ==^> seeding 25 verified benchmark tasks + cached responses
    python scripts\seed_demo_data.py
)

REM ---- 5 · launch -----------------------------------------------------------
if "%~1"=="--no-run" goto :done
if "%~2"=="--no-run" goto :done

echo ==^> launching Streamlit on http://localhost:8501
streamlit run app.py
goto :eof

:done
echo ==^> setup complete. Run: .venv\Scripts\activate ^&^& streamlit run app.py
endlocal
