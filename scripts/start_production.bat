@echo off
rem PharmaSentinel production start for Windows, without Docker.
rem Double-click this file, or run from a terminal:  scripts\start_production.bat
rem First run: creates .venv and installs the project. Every run: checks, then starts the server.
setlocal
cd /d "%~dp0.."

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment in .venv ...
    python -m venv .venv || goto :fail
    ".venv\Scripts\python.exe" -m pip install --quiet --upgrade pip
    echo Installing PharmaSentinel and its dependencies ...
    ".venv\Scripts\python.exe" -m pip install --quiet -e . || goto :fail
)

".venv\Scripts\python.exe" scripts\run_production.py %*
set EXITCODE=%errorlevel%
if not "%EXITCODE%"=="0" pause
exit /b %EXITCODE%

:fail
echo.
echo Setup failed. Check that Python 3.10 or newer is installed and on PATH.
pause
exit /b 1
