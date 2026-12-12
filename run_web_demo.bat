@echo off
rem 换装网页 Demo：启动后自动打开 http://127.0.0.1:7860
rem ComfyUI 没开的话会自动在后台启动；关掉这个窗口就全部退出。
cd /d "%~dp0"
".venv\Scripts\python.exe" web_demo.py %*
pause
