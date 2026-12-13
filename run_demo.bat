@echo off
rem All web demos on one page (instruction edit, clothes swap, text-to-image): opens http://127.0.0.1:7860 when ready.
rem Starts ComfyUI in the background if it is not running; closing this window stops what it started.
rem Keep this file ASCII-only: cmd misreads UTF-8 comments and runs fragments of them as commands.
cd /d "%~dp0"
".venv\Scripts\python.exe" demo.py %*
pause
