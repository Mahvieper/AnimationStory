@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

if not exist ".venv-chatterbox\Scripts\python.exe" (
    echo Chatterbox environment not found:
    echo   %CD%\.venv-chatterbox\Scripts\python.exe
    echo.
    echo Create it once with:
    echo   python -m venv .venv-chatterbox
    echo   .venv-chatterbox\Scripts\pip install chatterbox-tts
    pause
    exit /b 1
)

rem If the server is already running, just open it in the browser.
powershell -NoProfile -Command "$c=New-Object Net.Sockets.TcpClient; try { $c.Connect('127.0.0.1',7861); exit 0 } catch { exit 1 }" >nul 2>&1
if not errorlevel 1 (
    echo Chatterbox TTS dashboard is already running.
    start "" "http://127.0.0.1:7861/"
    exit /b 0
)

echo Starting Chatterbox TTS dashboard at http://127.0.0.1:7861/
echo The model loads on the first line (~1 min). Close this window or press Ctrl+C to stop.
echo.
".venv-chatterbox\Scripts\python.exe" scripts\chatterbox_dashboard.py --open
if errorlevel 1 pause
