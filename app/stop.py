"""关掉换装网页和本程序启动的 ComfyUI，包括留在后台、没有窗口的。只用 Python 标准库。

  - 网页（server.py）：让它自己退出，它启动的 ComfyUI 跟着一起关。
  - 本程序以前启动、但没跟着关掉的 ComfyUI（比如网页被强行结束了）：按启动时记下的进程号结束它。
  - 不是本程序启动的 ComfyUI（你先开的，或者别的程序开的）不会被关。想让它把模型占的内存放出来，用 clean_cache.bat。

用法：双击 stop.bat，或者在 app 目录下运行
    python stop.py              关闭
    python stop.py --list       只列出在运行的，不关闭
    python stop.py --port 7870  网页不在 config.json 写的端口上时，告诉它是哪个
"""
import argparse
import json
import socket
import sys
import time
import urllib.request

import client
from client import SwapError

_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # 只连本机，不走代理


def web_call(port, path, payload=None):
    """调本程序的网页。没开、或者那个端口上是别的程序时返回 None。"""
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, headers={"Content-Type": "application/json"})
    try:
        with _opener.open(req, timeout=10) as r:
            return json.loads(r.read())
    except (OSError, ValueError):
        return None


def port_open(port):
    try:
        socket.create_connection(("127.0.0.1", port), timeout=2).close()
        return True
    except OSError:
        return False


def stop_web(port, dry):
    """让网页退出，返回它退出前报告的状态；没在运行（或者关不了）时返回 None。"""
    info = web_call(port, "/api/ping")
    if not isinstance(info, dict) or info.get("app") != "swap":
        if isinstance(web_call(port, "/api/models"), dict):  # 是换装网页，但没有 /api/ping：加这个功能之前启动的
            print(f"网页：端口 {port} 上开着的是旧代码启动的换装网页，没法让它自己退出，这次不动它。\n"
                  "      请手动关掉它的窗口；之后新开的就能用这个脚本关了")
        elif port_open(port):
            print(f"网页：端口 {port} 上是别的程序，没有动它")
        else:
            print(f"网页：没在运行（端口 {port}）")
        return None
    what = f"网页（端口 {port}）" + ("和它启动的 ComfyUI" if info["started_comfy"] else "")
    lost = f"。有 {info['active_jobs']} 个没跑完的任务，会被丢掉" if info["active_jobs"] else ""
    if dry:
        print(f"会关闭：{what}{lost}")
        return info
    web_call(port, "/api/shutdown", {})
    deadline = time.time() + 60
    while port_open(port):  # 进程退出（连同它启动的 ComfyUI）后端口才会关
        if time.time() > deadline:
            raise SwapError(f"{what}没有退出。请手动关掉它的窗口，再运行一次")
        time.sleep(0.5)
    print(f"已关闭：{what}{lost}")
    return info


def stop_leftover(dry):
    """结束本程序以前启动、还留在后台的 ComfyUI。返回有没有这样的进程。"""
    pid = client.leftover_server()
    if pid is None:
        return False
    if dry:
        print(f"会关闭：本程序启动后留在后台的 ComfyUI（PID {pid}）")
        return True
    client.kill_tree(pid)
    client.PID_FILE.unlink(missing_ok=True)
    for _ in range(20):  # 等它的端口关掉，后面的步骤才不会以为它还在
        if not client.server_up():
            break
        time.sleep(0.5)
    print(f"已关闭：本程序启动后留在后台的 ComfyUI（PID {pid}）")
    return True


def stop_all(port, dry):
    """关网页和本程序启动的 ComfyUI。返回 (网页退出前的状态或 None, 本程序启动的 ComfyUI 是不是都关了或将会关)。"""
    web = stop_web(port, dry)
    if dry and web and web["started_comfy"]:
        return web, True  # 真动手时，它启动的 ComfyUI 会跟着网页一起关
    return web, stop_leftover(dry) or bool(web and web["started_comfy"])


def main():
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="只列出在运行的，不关闭")
    ap.add_argument("--port", type=int, help="网页的端口，默认用 config.json 里的 port")
    a = ap.parse_args()
    try:
        config = client.load_config()  # 先读配置再看 --port：连哪个 ComfyUI 也写在里面
        _, own_comfy = stop_all(a.port or config["port"], a.list)
        if own_comfy:
            pass  # 上面已经说过关了哪个
        elif client.server_up():
            print(f"ComfyUI（{config['comfy_url']}）：还在运行。它不是本程序启动的，没有关它；"
                  "想让它把模型占的内存放出来，运行 clean_cache.bat")
        else:
            print("ComfyUI：没有本程序启动的在运行")
    except SwapError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
