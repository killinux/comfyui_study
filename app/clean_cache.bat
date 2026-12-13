@echo off
rem Clean up and restart the swap web app: the app quits (and the ComfyUI it started with it), a ComfyUI that is
rem still running unloads its models, temp files are deleted, results are deleted only after asking, and the app
rem reopens in a new window so edited code takes effect.
rem Options: --list shows what would happen, --outputs deletes results without asking, --no-restart skips reopening.
rem Keep this file ASCII-only: cmd misreads UTF-8 comments and runs fragments of them as commands.
cd /d "%~dp0"
set "PY=python"
if exist "..\.venv\Scripts\python.exe" set "PY=..\.venv\Scripts\python.exe"
"%PY%" clean_cache.py %*
pause
