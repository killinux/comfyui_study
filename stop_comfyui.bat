@echo off
rem Stop this project's ComfyUI and web demo, including ones running in the background. See stop_comfyui.py.
rem Keep this file ASCII-only: cmd misreads UTF-8 comments and runs fragments of them as commands.
cd /d "%~dp0"
".venv\Scripts\python.exe" stop_comfyui.py %*
pause
