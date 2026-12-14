@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" "dashboard\server.py" --open
) else (
  python "dashboard\server.py" --open
)
if errorlevel 1 pause
