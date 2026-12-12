@echo off
setlocal
rem Start ComfyUI from this project's venv (manual install).
rem When the console prints "To see the GUI go to: http://127.0.0.1:8188", open that address in Chrome/Edge.
rem Extra arguments are passed through, e.g.:  run_comfyui.bat --port 8189

rem Python code (including ComfyUI-Manager downloads) already follows the Windows system proxy, but git does not.
rem If a single system proxy is enabled, route this session's GitHub git traffic (custom node installs) through it.
set "PROXY_ON="
set "PROXY_ADDR="
for /f "tokens=3" %%v in ('reg query "HKCU\Software\Microsoft\Windows\CurrentVersion\Internet Settings" /v ProxyEnable 2^>nul ^| find "ProxyEnable"') do set "PROXY_ON=%%v"
for /f "tokens=3" %%v in ('reg query "HKCU\Software\Microsoft\Windows\CurrentVersion\Internet Settings" /v ProxyServer 2^>nul ^| find "ProxyServer"') do set "PROXY_ADDR=%%v"
if not "%PROXY_ON%"=="0x1" set "PROXY_ADDR="
if defined PROXY_ADDR (echo %PROXY_ADDR%| find "=" >nul && set "PROXY_ADDR=")
if defined PROXY_ADDR (
    set "GIT_CONFIG_COUNT=1"
    set "GIT_CONFIG_KEY_0=http.https://github.com.proxy"
    set "GIT_CONFIG_VALUE_0=http://%PROXY_ADDR%"
    echo [run_comfyui] git traffic to GitHub uses the system proxy %PROXY_ADDR%
)

cd /d "%~dp0ComfyUI"
"%~dp0.venv\Scripts\python.exe" main.py --enable-manager %*
pause
