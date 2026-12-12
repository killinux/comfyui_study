"""关掉本项目正在运行的 ComfyUI 和网页 Demo，包括在后台运行、没有窗口的。

只处理用本项目 .venv 里的 Python 启动的 main.py / web_demo.py / clothes_swap.py / api_demo.py，
连同它们的子进程一起结束，不影响其他程序。

用法：双击 stop_comfyui.bat，或者
    .venv\\Scripts\\python.exe stop_comfyui.py          关闭
    .venv\\Scripts\\python.exe stop_comfyui.py --list   只列出，不关闭
"""
import sys
from pathlib import Path

import psutil

VENV_PYTHON = (Path(__file__).resolve().parent / ".venv" / "Scripts" / "python.exe").resolve()
SCRIPTS = {"main.py", "web_demo.py", "clothes_swap.py", "api_demo.py"}


def project_processes():
    for p in psutil.process_iter(["exe", "cmdline"]):
        try:
            exe, cmd = p.info["exe"], p.info["cmdline"] or []
            if exe and Path(exe).resolve() == VENV_PYTHON and SCRIPTS & {Path(a).name for a in cmd[1:]}:
                yield p, " ".join(Path(a).name for a in cmd[1:])
        except (psutil.Error, OSError):
            continue


def main():
    sys.stdout.reconfigure(errors="replace")
    found = list(project_processes())
    if not found:
        print("没有在运行的 ComfyUI / 网页 Demo。")
        return
    for p, name in found:
        if "--list" in sys.argv:
            print(f"在运行：{name}（PID {p.pid}）")
            continue
        procs = p.children(recursive=True) + [p]
        for proc in procs:
            try:
                proc.kill()
            except psutil.Error:
                pass
        print(f"已关闭：{name}（PID {p.pid}，连同 {len(procs) - 1} 个子进程）")


if __name__ == "__main__":
    main()
