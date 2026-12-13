"""和 ComfyUI 通信：提交工作流、上传图片、取回结果；ComfyUI 没开时在后台启动它。只用 Python 标准库。

连哪个 ComfyUI、没开时去哪里启动，都写在同目录的 config.json 里：
    comfy_url     ComfyUI 的地址，默认 http://127.0.0.1:8188
    comfy_dir     ComfyUI 的目录（里面有 main.py）。留空时依次找 ..\\ComfyUI 和 .\\ComfyUI
    comfy_python  运行 ComfyUI 的 Python。留空时在 ComfyUI 旁边找 .venv / venv / python_embeded
    comfy_args    启动 ComfyUI 时附加的参数，如 ["--port", "8189"]
    port          网页的端口，默认 7861
comfy_url 上已经有 ComfyUI 在运行时，后面三项用不到。
"""
import ctypes
import hashlib
import json
import os
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
OUTPUTS = APP_DIR / "outputs"
PID_FILE = OUTPUTS / "comfyui.pid"  # 本程序在后台启动的 ComfyUI 的进程号
CONFIG_FILE = APP_DIR / "config.json"
CONFIG = {"comfy_url": "http://127.0.0.1:8188", "comfy_dir": "", "comfy_python": "", "comfy_args": [], "port": 7861}
UPLOAD_FOLDER = "swap_app"  # 上传的照片放在 ComfyUI\input 下的这个子目录里
_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # 直连，不走系统代理


class SwapError(Exception):
    """可以预料的错误（缺模型、识别不到、ComfyUI 报错等），消息直接给用户看。"""


def load_config():
    if CONFIG_FILE.exists():
        try:
            CONFIG.update(json.loads(CONFIG_FILE.read_text(encoding="utf-8")))
        except ValueError as e:
            raise SwapError(f"{CONFIG_FILE} 不是合法的 JSON：{e}")
    CONFIG["comfy_url"] = CONFIG["comfy_url"].rstrip("/")
    return CONFIG


def api(path, payload=None, timeout=120):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(CONFIG["comfy_url"] + path, data=data, headers={"Content-Type": "application/json"})
    with _opener.open(req, timeout=timeout) as r:
        body = r.read()
    return json.loads(body) if body.strip() else None  # /free 这类接口成功时不返回内容


def server_up():
    """端口能连上就算在运行：内存紧张时 ComfyUI 可能要过好一会儿才回应 HTTP 请求。"""
    url = urllib.parse.urlsplit(CONFIG["comfy_url"])
    try:
        socket.create_connection((url.hostname, url.port or 80), timeout=3).close()
        return True
    except OSError:
        return False


def _python_in(env_dir):
    return next((p for p in (env_dir / "Scripts" / "python.exe", env_dir / "bin" / "python") if p.is_file()), None)


def locate_comfy():
    """返回 (ComfyUI 目录, 运行它的 Python)。config.json 里没填的，按常见的安装布局找。"""
    if CONFIG["comfy_dir"]:
        comfy_dir = (APP_DIR / CONFIG["comfy_dir"]).resolve()
    else:
        comfy_dir = next((d for d in (APP_DIR.parent / "ComfyUI", APP_DIR / "ComfyUI") if (d / "main.py").is_file()), None)
    if not comfy_dir or not (comfy_dir / "main.py").is_file():
        raise SwapError(f"{CONFIG['comfy_url']} 上没有 ComfyUI 在运行，也找不到 ComfyUI 的目录。\n"
                        f"请先启动 ComfyUI，或者在 {CONFIG_FILE} 的 comfy_dir 里填上它的目录（里面有 main.py）")
    if CONFIG["comfy_python"]:
        python = (APP_DIR / CONFIG["comfy_python"]).resolve()
    else:
        envs = [comfy_dir.parent / ".venv", comfy_dir / ".venv", comfy_dir.parent / "venv", comfy_dir / "venv"]
        portable = comfy_dir.parent / "python_embeded" / "python.exe"  # 官方便携版
        python = next(filter(None, map(_python_in, envs)), portable)
    if not python.is_file():
        raise SwapError(f"找到了 ComfyUI（{comfy_dir}），但找不到运行它的 Python。\n"
                        f"请在 {CONFIG_FILE} 的 comfy_python 里填上 python.exe 的路径")
    return comfy_dir, python


def start_server():
    """在后台启动 ComfyUI，等它能响应请求后返回进程对象。"""
    url = urllib.parse.urlsplit(CONFIG["comfy_url"])
    if url.hostname not in ("127.0.0.1", "localhost"):
        raise SwapError(f"连不上 {CONFIG['comfy_url']}。它不在本机，请先在那台机器上启动 ComfyUI")
    comfy_dir, python = locate_comfy()
    OUTPUTS.mkdir(exist_ok=True)
    log_path = OUTPUTS / "comfyui.log"
    print(f"ComfyUI 没在运行，正在后台启动 {comfy_dir}（日志：{log_path}）...", flush=True)
    flags = 0
    if os.name == "nt":
        # 有控制台窗口时让 ComfyUI 共用它：关掉窗口它也跟着退出，不会留在后台占内存；没有窗口时也不弹出新窗口
        flags = 0 if ctypes.windll.kernel32.GetConsoleWindow() else subprocess.CREATE_NO_WINDOW
    args = [str(python), "main.py", "--port", str(url.port or 80), *CONFIG["comfy_args"]]
    proc = subprocess.Popen(args, cwd=comfy_dir, stdout=open(log_path, "wb"), stderr=subprocess.STDOUT,
                            creationflags=flags)
    # 记下它的进程号和启动时间：万一本程序没来得及关掉它，stop.py 靠这条记录把它找出来
    PID_FILE.write_text(json.dumps({"pid": proc.pid, "started": process_started(proc.pid)}), encoding="utf-8")
    deadline = time.time() + 300
    while True:
        if proc.poll() is not None or time.time() > deadline:
            stop_server(proc)
            raise SwapError(f"ComfyUI 启动失败，请看日志 {log_path}")
        if server_up():
            try:
                api("/system_stats", timeout=30)
                return proc
            except OSError:
                pass
        time.sleep(1)


def process_started(pid):
    """进程的启动时间；没有这个进程时返回 None。进程号会被系统重复使用，所以认进程要连启动时间一起对。"""
    if os.name != "nt":
        return subprocess.run(["ps", "-o", "lstart=", "-p", str(pid)], capture_output=True, text=True).stdout.strip() or None
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.OpenProcess.restype = ctypes.c_void_p
    handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return None
    try:
        times = [ctypes.c_ulonglong() for _ in range(4)]  # 创建、退出、内核态、用户态；FILETIME 就是一个 64 位整数
        code = ctypes.c_ulong()
        ok = (kernel32.GetProcessTimes(ctypes.c_void_p(handle), *map(ctypes.byref, times))
              and kernel32.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(code)))
        return times[0].value if ok and code.value == 259 else None  # 259 = STILL_ACTIVE，进程还活着
    finally:
        kernel32.CloseHandle(ctypes.c_void_p(handle))


def kill_tree(pid):
    if os.name == "nt":  # venv 里的 python.exe 会再启动一个真正的解释器子进程，所以要连同进程树一起结束
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True)
    else:
        os.kill(pid, signal.SIGTERM)


def stop_server(proc):
    kill_tree(proc.pid)
    PID_FILE.unlink(missing_ok=True)


def leftover_server():
    """本程序以前启动、现在还在运行的 ComfyUI 的进程号；没有就返回 None，顺手删掉过期的记录。"""
    try:
        record = json.loads(PID_FILE.read_text(encoding="utf-8"))
        if record["started"] is not None and process_started(record["pid"]) == record["started"]:
            return record["pid"]
    except (OSError, ValueError, LookupError, TypeError):
        pass
    PID_FILE.unlink(missing_ok=True)
    return None


def ensure_server():
    """ComfyUI 没在运行就启动它。返回新启动的进程；本来就在运行时返回 None。"""
    return None if server_up() else start_server()


def upload_image(path):
    """把图片传进 ComfyUI 的 input 目录，返回 LoadImage 用的名字（按内容命名，同一张图不会重复存）。"""
    data = Path(path).read_bytes()
    name = f"{hashlib.sha1(data).hexdigest()[:16]}{Path(path).suffix.lower()}"
    boundary = uuid.uuid4().hex
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\n'
             f"Content-Type: application/octet-stream\r\n\r\n".encode(), data, b"\r\n"]
    for field, value in (("subfolder", UPLOAD_FOLDER), ("overwrite", "true")):
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"\r\n\r\n{value}\r\n'.encode())
    parts.append(f"--{boundary}--\r\n".encode())
    req = urllib.request.Request(CONFIG["comfy_url"] + "/upload/image", data=b"".join(parts),
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with _opener.open(req, timeout=120) as r:
        info = json.loads(r.read())
    return f"{info['subfolder']}/{info['name']}" if info.get("subfolder") else info["name"]


def fetch_bytes(img):
    """取回一个输出文件的内容。img 是 /history 里 images 列表中的一项。"""
    query = urllib.parse.urlencode({"filename": img["filename"], "subfolder": img.get("subfolder", ""),
                                    "type": img.get("type", "output")})
    with _opener.open(f"{CONFIG['comfy_url']}/view?{query}", timeout=300) as r:
        return r.read()


def run(nodes, label):
    """提交工作流并等它跑完，返回各输出节点的结果。"""
    try:
        prompt_id = api("/prompt", {"prompt": nodes})["prompt_id"]
    except urllib.error.HTTPError as e:
        raise SwapError("ComfyUI 拒绝了这个工作流：\n" + e.read().decode("utf-8", "replace")[:2000])
    start = last = time.time()
    while True:
        try:
            entry = api(f"/history/{prompt_id}").get(prompt_id)
        except OSError:
            if not server_up():
                raise SwapError(f"ComfyUI 意外退出了（{label}）")
            entry = None  # 一时没回应（比如内存紧张），继续等
        status = (entry or {}).get("status", {})
        if status.get("status_str") == "error":
            messages = dict(m for m in status.get("messages", []) if m[0] in ("execution_error", "execution_interrupted"))
            if "execution_interrupted" in messages:
                raise SwapError(f"任务在 ComfyUI 里被中断了（{label}）")
            err = messages.get("execution_error", {})
            raise SwapError(f"ComfyUI 执行出错（{label}，节点 {err.get('node_type')}）：{err.get('exception_message')}")
        if status.get("completed"):
            break
        if time.time() - last >= 15:
            print(f"    {label}：已运行 {time.time() - start:.0f}s ...", flush=True)
            last = time.time()
        time.sleep(0.5)
    print(f"    {label}：完成，用时 {time.time() - start:.1f}s", flush=True)
    return entry["outputs"]
