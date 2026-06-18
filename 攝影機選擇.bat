@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"
set "VENV_PY=%~dp0.venv\Scripts\python.exe"

"!VENV_PY!" "%~dp0setup_camera.py"
pause
