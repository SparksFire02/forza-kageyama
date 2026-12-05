@echo off
cd /d "%~dp0"
if exist "%~dp0Forza Design Studio.exe" (
    start "" "%~dp0Forza Design Studio.exe"
    exit /b 0
)
start "" pythonw "%~dp0Tools\fh6_desktop_app.py"
