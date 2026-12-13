"""关掉本项目正在运行的 ComfyUI 和网页 Demo，包括在后台运行、没有窗口的。

只处理用本项目 .venv 里的 Python 启动的 main.py / demo.py / clothes_swap.py / flux_demo.py / api_demo.py，
连同它们的子进程一起结束，不影响其他程序。

用法：双击 stop_comfyui.bat，或者
    .venv\\Scripts\\python.exe stop_comfyui.py          关闭
    .venv\\Scripts\\python.exe stop_comfyui.py --list   只列出，不关闭
"""
import sys
from pathlib import Path

import psutil

VENV_PYTHON = (Path(__file__).resolve().parent / ".venv" / "Scripts" / "python.exe").resolve()
SCRIPTS = {"main.py", "demo.py", "clothes_swap.py", "flux_demo.py", "api_demo.py",
           "web_demo.py", "t2i_demo.py"}  # 后两个是合并进 demo.py 之前的网页 Demo，留着以便关掉还在运行的旧进程


def project_processes():
    for p in psutil.process_iter(["exe", "cmdline"]):
        try:
            exe, cmd = p.info["exe"], p.info["cmdline"] or []
            if exe and Path(exe).resolve() == VENV_PYTHON and SCRIPTS & {Path(a).name for a in cmd[1:]}:
                yield p, " ".join(Path(a).name for a in cmd[1:])
        except (psutil.Error, OSError):
            continue


def stop(found):
    """结束这些进程和它们的子进程，等它们真正退出（占用的文件也就释放了），返回 [(名字, PID, 子进程数)]。"""
    trees = []
    for p, name in found:  # 先记下每棵进程树再动手：网页 Demo 启动的 ComfyUI 也在它的子进程里
        try:
            trees.append((name, p, p.children(recursive=True)))
        except psutil.Error:
            trees.append((name, p, []))
    procs = [proc for _, p, children in trees for proc in children + [p]]
    for proc in procs:
        try:
            proc.kill()
        except psutil.Error:
            pass
    psutil.wait_procs(procs, timeout=10)
    return [(name, p.pid, len(children)) for name, p, children in trees]


def main():
    sys.stdout.reconfigure(errors="replace")
    found = list(project_processes())
    if not found:
        print("没有在运行的 ComfyUI / 网页 Demo。")
    elif "--list" in sys.argv:
        for p, name in found:
            print(f"在运行：{name}（PID {p.pid}）")
    else:
        for name, pid, children in stop(found):
            print(f"已关闭：{name}（PID {pid}，连同 {children} 个子进程）")


if __name__ == "__main__":
    main()
