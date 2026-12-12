@echo off
rem Stop ComfyUI and the web demo, delete temp files, ask whether to delete generated images,
rem then reopen whatever was running, so edited code takes effect.
rem Options: --list shows what would happen, --outputs deletes images without asking, --no-restart skips reopening.
rem Keep this file ASCII-only: cmd misreads UTF-8 comments and runs fragments of them as commands.
cd /d "%~dp0"
".venv\Scripts\python.exe" clean_cache.py %*
pause
