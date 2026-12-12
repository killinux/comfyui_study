@echo off
rem Text-to-image web demo: opens http://127.0.0.1:7861 when ready.
rem Starts ComfyUI in the background if it is not running; closing this window stops what it started.
rem Keep this file ASCII-only: cmd misreads UTF-8 comments and runs fragments of them as commands.
cd /d "%~dp0"
".venv\Scripts\python.exe" t2i_demo.py %*
pause
