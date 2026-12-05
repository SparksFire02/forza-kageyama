@echo off
title FH6 Paint Studio
cd /d "D:\Sponsor Logos"

:: Check if FH6 Paint Studio is already listening on port 8765
powershell -NoProfile -Command "try { $c = New-Object System.Net.Sockets.TcpClient('127.0.0.1', 8765); $c.Close(); exit 0 } catch { exit 1 }"
if %errorlevel%==0 (
    echo FH6 Paint Studio is already running — opening browser...
    start "" "http://127.0.0.1:8765/"
    exit /b 0
)

echo Starting FH6 Paint Studio at http://127.0.0.1:8765/ ...
python "D:\Sponsor Logos\Tools\fh6_paint_studio.py"
pause
