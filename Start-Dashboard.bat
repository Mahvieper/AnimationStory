@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Python virtual environment not found:
    echo   %CD%\.venv\Scripts\python.exe
    echo Run setup.ps1 first.
    pause
    exit /b 1
)

rem If the server is already running, just open it in the browser.
powershell -NoProfile -Command "$c=New-Object Net.Sockets.TcpClient; try { $c.Connect('127.0.0.1',8765); exit 0 } catch { exit 1 }" >nul 2>&1
if not errorlevel 1 (
    echo Cartoon story dashboard is already running.
    start "" "http://127.0.0.1:8765/"
    exit /b 0
)

echo Starting cartoon story dashboard at http://127.0.0.1:8765/
echo Close this window or press Ctrl+C to stop the server.
echo.
".venv\Scripts\python.exe" dashboard.py --port 8765 --open
if errorlevel 1 pause
