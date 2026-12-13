@echo off
rem Clothes-swap web app: opens http://127.0.0.1:7861 when ready. Extra arguments are passed on, e.g. run.bat --port 7870
rem The app uses only the Python standard library, so any Python 3.9+ works: the ComfyUI venv next to this folder
rem when there is one, otherwise "python" from PATH.
rem Keep this file ASCII-only: cmd misreads UTF-8 comments and runs fragments of them as commands.
cd /d "%~dp0"
set "PY=python"
if exist "..\.venv\Scripts\python.exe" set "PY=..\.venv\Scripts\python.exe"
"%PY%" server.py %*
rem Exit code 3: clean_cache.py asked the server to quit and reopens it in a new window, so close this one.
if %errorlevel%==3 exit /b
pause
