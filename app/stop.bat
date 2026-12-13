@echo off
rem Stop the swap web app and the ComfyUI it started, including one left running in the background without a window.
rem A ComfyUI that this app did not start is left alone. Use --list to only show what is running.
rem Keep this file ASCII-only: cmd misreads UTF-8 comments and runs fragments of them as commands.
cd /d "%~dp0"
set "PY=python"
if exist "..\.venv\Scripts\python.exe" set "PY=..\.venv\Scripts\python.exe"
"%PY%" stop.py %*
pause
