@echo off
cd /d "%~dp0"
"%~dp0.venv\Scripts\pythonw.exe" -u "%~dp0fastapi_server.py"