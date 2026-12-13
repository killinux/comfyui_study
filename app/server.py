"""换装网页：上传照片，选模型、要换的衣物，写一句新衣服的描述。

在 app 目录下运行（或者双击 run.bat）：
    python server.py
浏览器会自动打开 http://127.0.0.1:7861 。加 --no-browser 不自动打开浏览器，--port 换端口（也可以改 config.json）。

ComfyUI 没开的话会在后台自动启动，关掉本程序时一起关闭；已经开着的话就直接用它，关掉本程序时它不受影响。
显卡一次只跑一个任务，多个任务按提交顺序排队。结果保存在 outputs\\web\\<任务 id>\\。
只用 Python 标准库；只监听本机（127.0.0.1）。
"""
import argparse
import base64
import binascii
import json
import queue
import random
import re
import sys
import threading
import time
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import client
import pipeline
from client import SwapError

HOST = "127.0.0.1"
PAGE = client.APP_DIR / "web" / "index.html"
JOBS_DIR = client.OUTPUTS / "web"
MAX_IMAGE = 30 * 1024 * 1024  # 上传的照片最大 30MB
CONTENT_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".webp": "image/webp", ".bmp": "image/bmp"}
QUIT_CODE = 3  # 被 clean_cache.py 要求退出时的退出码：run.bat 看到它就直接关窗口，不停在“按任意键继续”

jobs = {}              # 任务 id -> 状态
tasks = queue.Queue()  # 显卡一次只跑一个任务
# 本程序启动的 ComfyUI；上一个任务用的模型；网页端口；启动时开不开浏览器；是不是被 clean_cache.py 要求退出的
state = {"comfy": None, "loaded": None, "port": None, "browser": True, "quit": False}


def image_suffix(data):
    """按文件头认图片格式，不看文件名。"""
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    return ".bmp" if data[:2] == b"BM" else None


def number(body, key, kind, low, high, default=None):
    """表单里的数字：没填用默认值，填了就限制在范围内。"""
    value = body.get(key)
    if value is None or str(value).strip() == "":
        return default
    return min(max(kind(value), low), high)


def model_list():
    """给页面的模型列表。每次都重读 models.json、重新问 ComfyUI 有哪些文件，所以改清单、下完模型后刷新页面就行。"""
    models, default, files = pipeline.load_models()
    up, listing, out = client.server_up(), {}, []
    for m in models.values():
        hint = None
        try:
            missing = pipeline.missing_files(m, listing) if up else []
            hint = pipeline.missing_hint(m, missing, files) if missing else None
        except OSError as e:
            hint = f"读不到 ComfyUI 的模型列表：{e}"
        out.append({"id": m["id"], "name": m["name"], "kind": m["kind"], "about": m["about"], "steps": m["steps"],
                    "guidance": m["guidance"], "refine": m["refine"], "available": hint is None, "hint": hint})
    return {"default": default, "models": out}


def create_job(body):
    models, default, files = pipeline.load_models()
    model = pipeline.get_model(models, str(body.get("model") or default))
    try:
        data = base64.b64decode(body.get("image") or "", validate=True)
    except (binascii.Error, ValueError, TypeError):
        raise SwapError("照片数据不对，请重新选择照片")
    suffix = image_suffix(data)
    if not suffix:
        raise SwapError("请选择一张 png / jpg / webp / bmp 格式的照片")
    if len(data) > MAX_IMAGE:
        raise SwapError("照片太大了，请控制在 30MB 以内")
    try:
        o = pipeline.Options(
            target=str(body.get("target") or "").strip(), prompt=str(body.get("prompt") or "").strip(),
            mask_only=bool(body.get("mask_only")), paste_back=body.get("paste_back") is not False,
            threshold=number(body, "threshold", float, 0.05, 0.95, 0.5), grow=number(body, "grow", int, 0, 128, 16),
            feather=number(body, "feather", int, 1, 31, 24), steps=number(body, "steps", int, 1, 60),
            guidance=number(body, "guidance", float, 0.0, 100.0), refine=number(body, "refine", float, 0.0, 1.0))
        seed = number(body, "seed", int, 0, 2**64 - 1, random.randrange(2**32))
    except (ValueError, TypeError):
        raise SwapError("高级设置里的数字格式不对")
    if len(o.prompt) > 2000 or len(o.target) > 200:
        raise SwapError("描述太长了")
    pipeline.check_request(model, o)

    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True)
    job = {"id": job_id, "status": "queued", "stage": "排队中", "created": time.time(), "dir": job_dir, "model": model,
           "model_files": files, "options": o, "seed": seed, "input": job_dir / f"input{suffix}",
           "files": {"input": f"input{suffix}"}, "coverage": None, "size": None, "error": None}
    job["input"].write_bytes(data)
    jobs[job_id] = job
    tasks.put(job)
    return job_id


def process(job):
    model, o = job["model"], job["options"]
    if not client.server_up():  # 比如 ComfyUI 被手动关掉了
        job["stage"] = "启动 ComfyUI"
        state["comfy"] = client.start_server()
    pipeline.check_model(model, job["model_files"])
    redraw = f"{model['name']} 换装"
    uses_mask = model["kind"] == "fill" or o.paste_back or o.mask_only
    job["stage"] = "识别衣物" if uses_mask else redraw

    def on_mask(out):
        job["coverage"] = out["coverage"]
        job["files"]["mask"] = out["mask"].name
        if out["coverage"] and not o.mask_only:
            job["stage"] = redraw

    out = pipeline.swap_one(job["input"], model, o, job["seed"], job["dir"], on_mask=on_mask)
    if out["coverage"] == 0:
        raise SwapError(f"没有识别到“{o.target}”。换一个衣物名称，或者在高级设置里调低识别阈值")
    job["coverage"] = out["coverage"]
    for key in ("mask", "result", "compare"):
        if out[key]:
            job["files"][key] = out[key].name
    if out["result"]:
        job["size"] = "×".join(map(str, pipeline.png_size(out["result"].read_bytes()[:32])))
        state["loaded"] = model["id"]


def work():
    """显卡队列：一个一个处理任务。任何异常都写进任务，网页上能看到，任务不会一直停在“运行中”。"""
    while True:
        job = tasks.get()
        job.update(status="running", stage="准备中", started=time.time())
        try:
            process(job)
            job.update(status="done", stage="完成")
        except Exception as e:
            job.update(status="error", error=str(e) if isinstance(e, SwapError) else f"{type(e).__name__}: {e}")
        finally:
            job["finished"] = time.time()


def job_status(job):
    ahead = sum(1 for j in jobs.values() if j["status"] in ("queued", "running") and j["created"] < job["created"])
    started = job.get("started")
    elapsed = ((job.get("finished") or time.time()) - started) if started else 0
    return {"id": job["id"], "status": job["status"], "stage": job["stage"], "error": job["error"],
            "ahead": ahead if job["status"] == "queued" else 0, "elapsed": round(elapsed), "seed": str(job["seed"]),
            "model": job["model"]["name"], "kind": job["model"]["kind"], "mask_only": job["options"].mask_only,
            "coverage": job["coverage"], "size": job["size"], "warm": state["loaded"] == job["model"]["id"],
            "files": {key: f"files/{job['id']}/{name}" for key, name in job["files"].items()}}


class Handler(BaseHTTPRequestHandler):
    server_version = "SwapApp"

    def log_message(self, *args):  # 不把每次轮询都打到控制台上
        pass

    def reply(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")  # 页面和状态每次都取新的，改了页面刷新一下就生效
        self.end_headers()
        self.wfile.write(body)

    def reply_json(self, data, status=200):
        self.reply(status, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def local(self):
        """只接受用本机地址打开的页面发来的请求，别的网站的脚本碰不到这个服务。"""
        if self.headers.get("Host") in (f"127.0.0.1:{state['port']}", f"localhost:{state['port']}"):
            return True
        self.reply_json({"error": "只能用本机地址访问"}, 403)
        return False

    def do_GET(self):
        if not self.local():
            return
        path = self.path.split("?")[0]
        job = re.fullmatch(r"/api/jobs/(\w+)", path)
        file = re.fullmatch(r"/files/(\w+)/([\w.-]+)", path)
        try:
            if path == "/":
                self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/models":
                self.reply_json(model_list())
            elif path == "/api/ping":  # clean_cache.py 用它确认这个端口上是本程序，并照原来的方式重新打开
                active = sum(1 for j in jobs.values() if j["status"] in ("queued", "running"))
                self.reply_json({"app": "swap", "active_jobs": active, "started_comfy": state["comfy"] is not None,
                                 "browser": state["browser"]})
            elif job and job[1] in jobs:
                self.reply_json(job_status(jobs[job[1]]))
            elif file and file[1] in jobs and file[2] in jobs[file[1]]["files"].values():  # 只给这个任务自己的文件
                name = file[2]
                self.reply(200, (jobs[file[1]]["dir"] / name).read_bytes(), CONTENT_TYPES[name[name.rindex("."):]])
            else:
                self.reply_json({"error": "没有这个地址"}, 404)
        except SwapError as e:
            self.reply_json({"error": str(e)}, 500)

    def do_POST(self):
        if not self.local():
            return
        if self.path not in ("/api/jobs", "/api/shutdown"):
            return self.reply_json({"error": "没有这个地址"}, 404)
        # 只收 JSON：别的网站的页面发不出这种请求（浏览器会先做跨域检查）
        if not (self.headers.get("Content-Type") or "").startswith("application/json"):
            return self.reply_json({"error": "请求格式不对"}, 415)
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_IMAGE * 4 // 3 + 65536:  # 照片是 base64 编码的，比原文件大三分之一
            return self.reply_json({"error": "照片太大了，请控制在 30MB 以内"}, 413)
        try:
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError
            if self.path == "/api/shutdown":  # clean_cache.py 让本程序退出：先答复，再停止接收请求
                state["quit"] = True
                self.reply_json({"ok": True})
                threading.Thread(target=self.server.shutdown, daemon=True).start()
            else:
                self.reply_json({"id": create_job(body)})
        except ValueError:
            self.reply_json({"error": "请求格式不对"}, 400)
        except SwapError as e:
            self.reply_json({"error": str(e)}, 400)


class Server(ThreadingHTTPServer):
    allow_reuse_address = False  # Windows 上开着这个选项时，端口被别的程序占着也能绑定成功，两边会抢请求
    daemon_threads = True

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):  # 浏览器中途断开不算出错，别的照常打印
            super().handle_error(request, client_address)


def main():
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, help="网页端口，默认用 config.json 里的 port")
    ap.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    a = ap.parse_args()
    state["browser"] = not a.no_browser
    try:
        config = client.load_config()  # 先读配置再看 --port：连哪个 ComfyUI 也写在里面
        state["port"] = a.port or config["port"]
        models, default, files = pipeline.load_models()
        try:
            httpd = Server((HOST, state["port"]), Handler)
        except OSError as e:
            raise SwapError(f"端口 {state['port']} 用不了（{e}）。可能已经开着一个了；要换端口就加 --port")
        state["comfy"] = client.ensure_server()
        listing = {}
        for m in models.values():
            missing = pipeline.missing_files(m, listing)
            print(f"{m['name']}：{'缺模型文件，运行 python download.py ' + m['id'] if missing else '就绪'}"
                  f"{'（默认）' if m['id'] == default else ''}", flush=True)
    except SwapError as e:
        sys.exit(str(e))
    except OSError as e:
        sys.exit(f"和 ComfyUI（{client.CONFIG['comfy_url']}）通信出错：{e}")

    threading.Thread(target=work, daemon=True).start()
    url = f"http://{HOST}:{state['port']}"
    print(f"换装网页已启动：{url}（按 Ctrl+C 或关掉窗口退出）", flush=True)
    if not a.no_browser:
        threading.Timer(1.0, webbrowser.open, [url]).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if state["comfy"]:
            client.stop_server(state["comfy"])
    if state["quit"]:
        sys.exit(QUIT_CODE)


if __name__ == "__main__":
    main()
