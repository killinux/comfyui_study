"""清理缓存并重启：关掉本项目的 ComfyUI 和网页 Demo，删掉临时文件，再把刚才开着的服务重新打开。

改了代码之后双击 clean_cache.bat，重新打开的服务用的就是新代码：
  - 缓存都在进程内存里（加载好的模型、各节点算过的结果、已经读进来的代码），进程一关就清空了；
  - 网页 Demo 的页面不让浏览器缓存，刷新一下就是新页面；
  - 命令行 clothes_swap.py 每次运行都重新读代码，不需要清理。
磁盘上默认只删临时文件；生成的图片和上传的照片会先问你要不要删。模型、代码和设置都不动。

用法：双击 clean_cache.bat，或者
    .venv\\Scripts\\python.exe clean_cache.py                关服务、删临时文件、问要不要删图片，再重新打开刚才开着的服务
    .venv\\Scripts\\python.exe clean_cache.py --outputs      生成的图片也直接删，不再询问
    .venv\\Scripts\\python.exe clean_cache.py --no-restart   清理完不重新打开
    .venv\\Scripts\\python.exe clean_cache.py --list         只列出会做什么，不动手
"""
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import stop_comfyui

ROOT = Path(__file__).resolve().parent
COMFY = ROOT / "ComfyUI"
KEEP = {"_output_images_will_be_put_here"}  # ComfyUI 仓库自带的占位文件，删了子模块会显示有改动


CODE_DIRS = (ROOT, ROOT / "demos")  # 本项目自己的 Python 代码目录；app/ 由 app\clean_cache.bat 自己清理


def temp_files():
    """随时可以删的：ComfyUI 的预览图、本项目代码的字节码缓存（根目录和 demos/ 下的 __pycache__，
    包括已经删掉的模块留下的 .pyc）。"""
    return [*(COMFY / "temp").glob("*"), *(p for d in CODE_DIRS for p in d.glob("__pycache__"))]


def output_files():
    """生成的图片和上传的照片。命令行 --out 指定的结果目录和 outputs/capability 不在其中。"""
    return [*(ROOT / "outputs" / "web_demo").glob("*"),                       # 换装 Demo 每个任务的照片和结果
            *(ROOT / "outputs" / "edit_demo").glob("*"),                      # 指令编辑 Demo 每个任务的照片和结果
            *(ROOT / "outputs" / "fill_demo").glob("*"),                      # 局部重绘 Demo 每个任务的照片、蒙版和结果
            *(ROOT / "outputs" / "t2i_demo").glob("*"),                       # 文生图 Demo 每个任务的结果
            *(ROOT / "outputs" / "vswap_demo").glob("*"),                     # 视频换装 Demo 每个任务的视频和结果
            *(ROOT / "outputs" / "i2v_demo").glob("*"),                       # 图生视频 Demo 每个任务的图片和视频
            *(ROOT / "outputs" / "ltx_demo").glob("*"),                       # 图生视频（LTX-2.5）Demo 每个任务的图片和视频
            *(p for p in (COMFY / "output").glob("*") if p.name not in KEEP),  # ComfyUI 存的图片
            *(COMFY / "input").glob("cs_*")]                                   # 脚本上传给 ComfyUI 的照片和视频


def size(path):
    if path.is_file():
        return path.stat().st_size
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def human(n):
    return f"{n / 2**20:.1f} MB" if n >= 2**20 else f"{n / 2**10:.0f} KB"


def remove(label, paths, dry):
    if not paths:
        print(f"{label}：没有")
        return
    total = sum(size(p) for p in paths)
    if dry:
        print(f"会删除：{label}，{len(paths)} 项，{human(total)}")
        return
    failed = []
    for p in paths:
        try:
            if p.is_dir():
                shutil.rmtree(p)
            else:
                p.unlink()
        except OSError:
            failed.append(p)
    print(f"已删除：{label}，{human(total - sum(size(p) for p in failed if p.exists()))}")
    for p in failed:
        print(f"  删不掉（可能被别的程序占用）：{p}")


def ask(question):
    """在窗口里问 y/n；没法输入时当作 n（Windows 上 stdin 接空设备时 isatty() 也是 True，所以还要接住 EOF）。"""
    if not (sys.stdin and sys.stdin.isatty()):
        return False
    try:
        return input(f"{question}输入 y 回车删除，直接回车保留：").strip().lower() == "y"
    except EOFError:
        print()
        return False


def restart_plan(names):
    """根据关掉的进程，决定按什么顺序重新打开哪些启动脚本。"""
    args = [name.split() for name in names]
    plan = []
    # 只有 run_comfyui.bat 开的 ComfyUI 带 --enable-manager；网页 Demo 和命令行自己启动的 ComfyUI 不用单独重开
    if any("main.py" in a and "--enable-manager" in a for a in args):
        plan.append("run_comfyui.bat")
    # 三个网页 Demo 都在 demo.py 里；web_demo.py / t2i_demo.py 是合并之前的旧进程，重开时也换成新的
    if any({"demo.py", "web_demo.py", "t2i_demo.py"} & set(a) for a in args):
        plan.append("run_demo.bat")
    return plan


def launch(bat):
    """在新窗口里运行启动脚本，和双击一样；之后关掉清理窗口不影响它。"""
    subprocess.Popen(["cmd", "/c", str(bat)], cwd=bat.parent, creationflags=subprocess.CREATE_NEW_CONSOLE)


def wait_port(port, timeout):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=2).close()
            return True
        except OSError:
            time.sleep(2)
    return False


def main():
    sys.stdout.reconfigure(errors="replace")
    dry = "--list" in sys.argv

    # 1. 关服务：模型、节点缓存和已经读进来的代码都在进程内存里，关掉就清空了
    found = list(stop_comfyui.project_processes())
    plan = [] if "--no-restart" in sys.argv else restart_plan([name for _, name in found])
    if not found:
        print("没有在运行的 ComfyUI / 网页 Demo。")
    elif dry:
        for p, name in found:
            print(f"会关闭：{name}（PID {p.pid}）")
    else:
        for name, pid, children in stop_comfyui.stop(found):
            print(f"已关闭：{name}（PID {pid}，连同 {children} 个子进程）")
        print("加载的模型和缓存已随进程释放。")

    # 2. 临时文件
    remove("临时文件（ComfyUI 预览图、Python 字节码缓存）", temp_files(), dry)

    # 3. 生成的图片：默认先问
    outputs = output_files()
    label = "生成的图片和上传的照片（网页 Demo 的任务、ComfyUI/output、ComfyUI/input 里的 cs_*）"
    if dry or not outputs or "--outputs" in sys.argv:
        remove(label, outputs, dry)
    elif ask(f"{label}共 {human(sum(size(p) for p in outputs))}，要一起删掉吗？"):
        remove(label, outputs, False)
    else:
        print(f"保留：{label}。要删的话运行 clean_cache.bat --outputs")

    # 4. 重新打开刚才开着的服务：新进程重新读代码，改过的代码这时生效
    started = []
    for i, bat in enumerate(plan):
        if dry:
            print(f"会重新打开：{bat}")
            continue
        launch(ROOT / bat)
        started.append(bat)
        print(f"已在新窗口重新打开：{bat}")
        if i + 1 < len(plan):
            # 等 ComfyUI 开始监听再开下一个，不然下一个以为它没开，会再启动一个
            print("等 ComfyUI 启动好再打开下一个……")
            if not wait_port(8188, 300):
                rest = "、".join(plan[i + 1:])
                print(f"ComfyUI 5 分钟内没启动起来，{rest} 先不开。看看刚打开的窗口里的报错，好了再双击它们")
                break
    if not dry:
        if started:
            print("清理完了，服务已经用最新的代码重新打开。")
        else:
            print("清理完了。下次双击 run_demo.bat 或 run_comfyui.bat 启动，用的就是最新的代码。")


if __name__ == "__main__":
    main()
