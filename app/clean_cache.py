"""清理缓存并重启：释放 ComfyUI 里加载的模型和缓存，重启换装网页，删掉临时文件。只用 Python 标准库。

改了 app 里的 .py 之后双击 clean_cache.bat，重新打开的网页用的就是新代码。
（models.json 和 web\\index.html 不用重启，刷新浏览器就生效；命令行 swap.py 每次运行都重新读代码。）

它做这几件事：
  1. 和 stop.py 一样，关掉网页（server.py）和本程序启动的 ComfyUI，模型占的内存和显存随进程释放。
  2. ComfyUI 还开着的话（先开的那种，别的程序可能也在用），不关它，只让它卸载模型、清空节点缓存。
  3. 删临时文件：Python 的字节码缓存、ComfyUI 的预览图、后台启动 ComfyUI 时的日志。
  4. 结果和上传的照片先问要不要删：outputs\\web、outputs\\cli、ComfyUI 的 input\\swap_app。
  5. 网页刚才开着的话，在新窗口里按原来的端口重新打开。
模型文件、代码、models.json 和 config.json 都不动；别的程序的进程和文件也不碰。

用法：双击 clean_cache.bat，或者在 app 目录下运行
    python clean_cache.py               清理，问要不要删结果，再把网页重新打开
    python clean_cache.py --outputs     结果和上传的照片也直接删，不再询问
    python clean_cache.py --no-restart  清理完不重新打开网页
    python clean_cache.py --list        只列出会做什么，不动手
    python clean_cache.py --port 7870   网页不在 config.json 写的端口上时，告诉它是哪个
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

import client
import stop
from client import SwapError

APP = client.APP_DIR


# ---------- ComfyUI ----------

def memory():
    """ComfyUI 报告的 (空闲内存, 空闲显存)，单位 GB。"""
    stats = client.api("/system_stats", timeout=30)
    device = (stats.get("devices") or [{}])[0]
    return stats["system"]["ram_free"] / 2**30, device.get("vram_free", 0) / 2**30


def free_comfy(dry):
    """ComfyUI 还开着的话，让它卸载模型、清空节点缓存。返回它的缓存是不是确定清空了（没在运行也算）。"""
    if not client.server_up():
        print("ComfyUI：没在运行，模型和缓存都不在内存里")
        return True
    try:
        queue = client.api("/queue", timeout=30)
        busy = len(queue["queue_running"]) + len(queue["queue_pending"])
        seen = [memory()]
        if dry:
            print(f"会让 ComfyUI（{client.CONFIG['comfy_url']}）卸载模型、清空节点缓存，不关闭它"
                  + (f"。它还有 {busy} 个任务，要等跑完才生效" if busy else ""))
            return not busy
        client.api("/free", {"unload_models": True, "free_memory": True}, timeout=30)
        if busy:
            print(f"ComfyUI：还有 {busy} 个任务在跑或排队，已经告诉它跑完之后卸载模型、清空节点缓存")
            return False
        for _ in range(20):  # 卸载要一小会儿：等空闲内存和显存连续两秒不再变
            time.sleep(1)
            seen.append(memory())
            if len(seen) >= 4 and all(abs(a - b) < 0.1 for old in seen[-3:-1] for a, b in zip(seen[-1], old)):
                break
        print(f"ComfyUI：已卸载模型、清空节点缓存，没有关闭它。空闲内存 {seen[0][0]:.1f} → {seen[-1][0]:.1f} GB，"
              f"空闲显存 {seen[0][1]:.1f} → {seen[-1][1]:.1f} GB")
        return True
    except OSError as e:
        print(f"ComfyUI：没能让它释放内存（{e}）")
        return False


def reported(kind):
    """正在运行的 ComfyUI 报告的 input / temp 目录里的文件名。"""
    return {name.rsplit(" [", 1)[0] for name in client.api(f"/internal/files/{kind}", timeout=30)}


def names_in(folder):
    return {f.name for f in folder.iterdir() if f.is_file() and not f.name.startswith(".")} if folder.is_dir() else None


def comfy_folder():
    """ComfyUI 放 input 和 temp 的目录（一般就是 ComfyUI 的目录）。不在本机、或者确认不了时返回 None，那就不碰它那边的文件。
    ComfyUI 在运行时，目录里的文件要和它自己报告的对得上才算数，免得删到别的目录里去。"""
    if urllib.parse.urlsplit(client.CONFIG["comfy_url"]).hostname not in ("127.0.0.1", "localhost"):
        return None
    candidates = []
    try:
        candidates.append(client.locate_comfy()[0])
    except SwapError:
        pass
    if not client.server_up():
        return candidates[0] if candidates else None  # 没在运行：按 config.json 找到的那个
    try:
        # 模型目录的上两级就是它的基准目录（…\models\checkpoints → …），用了 --base-directory 时也对
        candidates += [Path(p).parents[1] for p in client.api("/internal/folder_paths", timeout=30).get("checkpoints", [])]
        inputs = reported("input")
    except (OSError, LookupError, TypeError):
        return None
    return next((c for c in candidates if names_in(c / "input") == inputs), None)


# ---------- 磁盘上的文件 ----------

def temp_files(comfy, comfy_up, comfy_clear):
    """随时可以删的。"""
    files = [*APP.glob("__pycache__")]
    if not comfy_up:
        # 后台启动 ComfyUI 时的日志。ComfyUI 开着时它可能正被占用；预览图则不用管，ComfyUI 每次启动都会自己清空
        return files + [*client.OUTPUTS.glob("comfyui.log")]
    try:
        # ComfyUI 的预览图，本程序的结果就是从这里取回来的。要等它的节点缓存清空才能删，不然相同的任务会去取已经删掉的图
        if comfy and comfy_clear and names_in(comfy / "temp") == reported("temp"):
            files += (comfy / "temp").glob("ComfyUI_temp_*")
    except OSError:
        pass
    return files


def result_files(comfy):
    """结果和上传的照片。命令行 --out 指定的其他目录不在其中。"""
    files = [*(client.OUTPUTS / "web").glob("*"), *(client.OUTPUTS / "cli").glob("*")]
    if comfy:
        files += (comfy / "input" / client.UPLOAD_FOLDER).glob("*")
    return files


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


def main():
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="只列出会做什么，不动手")
    ap.add_argument("--outputs", action="store_true", help="结果和上传的照片也直接删，不再询问")
    ap.add_argument("--no-restart", action="store_true", help="清理完不重新打开网页")
    ap.add_argument("--port", type=int, help="网页的端口，默认用 config.json 里的 port")
    a = ap.parse_args()
    dry = a.list
    try:
        config = client.load_config()  # 先读配置再看 --port：连哪个 ComfyUI 也写在里面
        port = a.port or config["port"]
        comfy = comfy_folder()  # 趁 ComfyUI 还开着先问清楚它的目录

        # 1. 网页和本程序启动的 ComfyUI：关掉（和 stop.py 一样）。加载的模型、任务记录、读进来的代码都随进程清空
        web, own_comfy = stop.stop_all(port, dry)

        # 2. 还开着的 ComfyUI 不是本程序启动的：不关它，只让它把模型和缓存放掉
        if dry and own_comfy:
            comfy_up, comfy_clear = False, True  # 真清理时它已经被关掉了
        else:
            comfy_clear = free_comfy(dry)
            comfy_up = client.server_up()

        # 3. 临时文件
        if comfy is None:
            print("ComfyUI 那边的文件（预览图、上传的照片）不动：确认不了它在本机的哪个目录")
        remove("临时文件（Python 字节码缓存、ComfyUI 的预览图和启动日志）", temp_files(comfy, comfy_up, comfy_clear), dry)

        # 4. 结果和上传的照片：默认先问
        results = result_files(comfy)
        label = "结果和上传的照片（outputs\\web、outputs\\cli、ComfyUI 的 input\\swap_app）"
        if dry or not results or a.outputs:
            remove(label, results, dry)
        elif ask(f"{label}共 {human(sum(size(p) for p in results))}，要一起删掉吗？"):
            remove(label, results, False)
        else:
            print(f"保留：{label}。要删的话运行 clean_cache.bat --outputs")

        # 5. 把刚才开着的网页重新打开：新进程重新读代码，改过的代码这时生效
        if web and not a.no_restart:
            args = ["--port", str(port)] + ([] if web["browser"] else ["--no-browser"])
            if dry:
                print(f"会在新窗口重新打开网页：run.bat {' '.join(args)}")
            elif os.name == "nt":
                subprocess.Popen(["cmd", "/c", str(APP / "run.bat"), *args], cwd=APP,
                                 creationflags=subprocess.CREATE_NEW_CONSOLE)
                print(f"已在新窗口重新打开网页：http://127.0.0.1:{port}")
            else:
                print(f"请重新运行：python server.py {' '.join(args)}")
        if not dry:
            print("清理完了。")
    except SwapError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
