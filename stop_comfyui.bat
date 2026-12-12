@echo off
rem 关掉本项目正在运行的 ComfyUI 和网页 Demo（包括在后台、没有窗口的），不影响其他程序。
cd /d "%~dp0"
".venv\Scripts\python.exe" stop_comfyui.py %*
pause
