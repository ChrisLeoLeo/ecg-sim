@echo off
setlocal
cd /d "%~dp004_simulation"

set "PYW="
if exist "%~dp0.conda_env\pythonw.exe" (
    set "PYW=%~dp0.conda_env\pythonw.exe"
) else if exist "%~dp0.venv\Scripts\pythonw.exe" (
    set "PYW=%~dp0.venv\Scripts\pythonw.exe"
) else if defined CONDA_PREFIX (
    if exist "%CONDA_PREFIX%\pythonw.exe" set "PYW=%CONDA_PREFIX%\pythonw.exe"
)

if "%PYW%"=="" (
    for /f "delims=" %%I in ('where pythonw.exe 2^>nul') do (
        set "PYW=%%I"
        goto :launch
    )
)

:launch
if "%PYW%"=="" (
    echo Could not find pythonw.exe in .conda_env, .venv, CONDA_PREFIX, or PATH.
    echo Run "pip install -r requirements.txt" inside a Python 3.12+ environment first.
    pause
    exit /b 1
)

start "" "%PYW%" -m src.desktop_app
