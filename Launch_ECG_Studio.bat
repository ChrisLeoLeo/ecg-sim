@echo off
cd /d "%~dp004_simulation"
start "" "%~dp0.conda_env\pythonw.exe" -m src.desktop_app
