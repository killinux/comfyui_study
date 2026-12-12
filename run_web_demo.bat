@echo off
rem Clothes-swap web demo: opens http://127.0.0.1:7860 when ready.
rem Starts ComfyUI in the background if it is not running; closing this window stops everything.
rem Keep this file ASCII-only: cmd misreads UTF-8 comments and runs fragments of them as commands.
cd /d "%~dp0"
".venv\Scripts\python.exe" web_demo.py %*
pause
