"""文生图网页 Demo：写一句描述，用 FLUX.1 一体化 checkpoint 在本机生成图片。

在 E:\\code\\othercode\\comfyui_study 下运行（或者双击 run_t2i_demo.bat）：
    .venv\\Scripts\\python.exe t2i_demo.py
浏览器会自动打开 http://127.0.0.1:7861 。ComfyUI 没开的话会在后台自动启动，关掉本程序时一起关闭。

它和换装 Demo（web_demo.py，端口 7860）是两个独立的程序，可以同时开着，共用同一个 ComfyUI。
两边轮流用时 ComfyUI 要来回换模型，每次切换后的第一张图会慢一些。

这个 Demo 只做文生图：不接收照片，也不经过换装流水线。出图流程和命令行版 flux_demo.py 相同（共用 build_nodes）。
加 --no-browser 则不自动打开浏览器。
"""
import asyncio
import random
import re
import sys
import threading
import time
import uuid
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from aiohttp import web

import clothes_swap as cs
import flux_demo as fd

ROOT = Path(__file__).resolve().parent
PAGE = ROOT / "web" / "t2i.html"
JOBS_DIR = ROOT / "outputs" / "t2i_demo"
HOST, PORT = "127.0.0.1", 7861
SIZES = {"832x1216", "1216x832", "1024x1024"}

jobs = {}                                   # 任务 id -> 状态
worker = ThreadPoolExecutor(max_workers=1)  # 显卡一次只跑一个任务，其余排队
comfy = {"proc": None, "ckpts": []}         # 本程序自己启动的 ComfyUI；可选的模型文件

# 这里可以加载社区微调的模型，其中有些会生成成人内容，所以涉及未成年人的描述一律不生成
MINOR_PROMPT = re.compile(
    r"\b(child(ren)?|kids?|minors?|under[- ]?aged?|pre[- ]?teens?|tweens?|teen(s|agers?|aged?)?|toddlers?|infants?|newborns?"
    r"|school[- ]?(girl|boy|kid|child(ren)?)s?|(little|young|small) (girl|boy)s?|lolis?|lolita|lolicon|shotas?|shotacon"
    r"|jailbait|jk|kindergarten(er)?s?|(elementary|primary|middle|junior high|high)[- ]school(er)?s?"
    r"|bab(y|ies)(?! (blue|pink))"
    r"|(?:[1-9]|1[0-7])\s*[- ]?\s*(?:yo|y/o|yrs?[- ]?old|years?[- ]?old))\b"
    r"|儿童|孩童|小孩|(?<![女男])孩子|未成年|幼女|幼童|幼儿|幼齿|萝莉|蘿莉|正太|小学生|初中生|中学生|高中生|少女|少年|女童|男童|婴儿|宝宝|童颜"
    r"|(?<![\d一二三四五六七八九十])(?:[1-9]|1[0-7]|[一二三四五六七八九十]|十[一二三四五六七])\s*岁",
    re.IGNORECASE)


def check_prompt(text):
    if MINOR_PROMPT.search(text):
        raise cs.SwapError("这个 Demo 不生成涉及未成年人的图像，请改一下描述")


def ensure_server():
    """ComfyUI 没在运行就启动它。换装 Demo 关掉时会把它自己启动的 ComfyUI 一起关掉，所以每个任务开始前都要看一眼。"""
    if not cs.server_up():
        comfy["proc"] = cs.start_server()


def flux_checkpoints():
    info = cs.api("/object_info/CheckpointLoaderSimple", timeout=120)
    return [c for c in cs.combo_options(info, "CheckpointLoaderSimple", "ckpt_name") if "flux" in c.lower()]


def process(job):
    """在后台线程里处理一个任务，状态写回 job，网页轮询读取。"""
    job.update(status="running", stage="生成中", started=time.time())
    a = job["args"]
    try:
        ensure_server()
        nodes = fd.build_nodes(a["ckpt"], a["prompt"], a["width"], a["height"], job["seed"], a["steps"], a["guidance"])
        outputs = cs.run(nodes, f"文生图 {job['id']}")
        dest = job["dir"] / "result.png"
        cs.fetch_output(outputs["8"]["images"][0], dest)
        job["files"]["result"] = dest.name
        job.update(status="done", stage="完成")
    except Exception as e:  # 任何错误都要在网页上显示出来，不能让任务一直停在“运行中”
        job.update(status="error", error=str(e) if isinstance(e, cs.SwapError) else f"{type(e).__name__}: {e}")
    finally:
        job["finished"] = time.time()


def bad(message):
    return web.json_response({"error": message}, status=400)


async def index(request):
    # no-cache：浏览器每次都要确认页面有没有变，改了 web/t2i.html 之后刷新一下就是新页面
    return web.FileResponse(PAGE, headers={"Cache-Control": "no-cache"})


async def models(request):
    try:
        comfy["ckpts"] = await asyncio.to_thread(flux_checkpoints)
    except OSError:
        pass  # ComfyUI 一时没回应（比如正在加载模型），先用上次查到的列表
    return web.json_response({"checkpoints": comfy["ckpts"]})


async def create_job(request):
    form = await request.post()
    prompt = str(form.get("prompt", "")).strip()
    if not prompt:
        return bad("请先写一句描述")
    if len(prompt) > 2000:
        return bad("描述太长了，请控制在 2000 个字符以内")
    size = str(form.get("size") or "832x1216").lower()
    if size not in SIZES:
        return bad("不支持这个尺寸")
    ckpt = str(form.get("ckpt") or "").strip() or (comfy["ckpts"][0] if comfy["ckpts"] else "")
    if ckpt not in comfy["ckpts"]:
        return bad("没有找到这个模型文件，刷新页面重新选一下")
    try:
        check_prompt(prompt)
        steps = min(max(int(form.get("steps") or 20), 4), 50)
        guidance = min(max(float(form.get("guidance") or 3.5), 1.0), 10.0)
        seed = int(form["seed"]) if str(form.get("seed", "")).strip() else random.randrange(2**32)
    except cs.SwapError as e:
        return bad(str(e))
    except ValueError:
        return bad("高级设置里的数字格式不对")

    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True)
    width, height = (int(v) for v in size.split("x"))
    args = {"prompt": prompt, "ckpt": ckpt, "width": width, "height": height, "steps": steps, "guidance": guidance}
    jobs[job_id] = {"id": job_id, "status": "queued", "stage": "排队中", "created": time.time(), "dir": job_dir,
                    "args": args, "seed": seed, "files": {}, "error": None}
    worker.submit(process, jobs[job_id])
    return web.json_response({"id": job_id})


async def job_status(request):
    job = jobs.get(request.match_info["job_id"])
    if not job:
        raise web.HTTPNotFound()
    ahead = sum(1 for j in jobs.values() if j["status"] in ("queued", "running") and j["created"] < job["created"])
    started = job.get("started")
    elapsed = ((job.get("finished") or time.time()) - started) if started else 0
    a = job["args"]
    return web.json_response({
        "status": job["status"], "stage": job["stage"], "error": job["error"],
        "ahead": ahead if job["status"] == "queued" else 0, "elapsed": round(elapsed),
        "seed": job["seed"], "prompt": a["prompt"], "size": f"{a['width']}×{a['height']}", "steps": a["steps"],
        "files": {key: f"/files/{job['id']}/{name}" for key, name in job["files"].items()},
    })


async def job_file(request):
    job = jobs.get(request.match_info["job_id"])
    name = request.match_info["name"]
    if not job or name not in job["files"].values():  # 只提供这个任务自己的文件
        raise web.HTTPNotFound()
    return web.FileResponse(job["dir"] / name)


def main():
    sys.stdout.reconfigure(errors="replace")
    try:
        ensure_server()
        comfy["ckpts"] = flux_checkpoints()
        if not comfy["ckpts"]:
            raise cs.SwapError("ComfyUI\\models\\checkpoints\\ 里没有 FLUX 的一体化 checkpoint（文件名里要带 flux）。"
                               "把模型文件放进去再启动")
    except cs.SwapError as e:
        if comfy["proc"]:
            cs.stop_server(comfy["proc"])
        sys.exit(str(e))

    app = web.Application(client_max_size=1024 * 1024)
    app.add_routes([web.get("/", index), web.get("/api/models", models), web.post("/api/jobs", create_job),
                    web.get("/api/jobs/{job_id}", job_status), web.get("/files/{job_id}/{name}", job_file)])
    url = f"http://{HOST}:{PORT}"

    async def announce(_app):
        print(f"文生图 Demo 已启动：{url}（按 Ctrl+C 或关掉窗口退出）", flush=True)
        if "--no-browser" not in sys.argv:
            threading.Timer(1.0, webbrowser.open, [url]).start()

    app.on_startup.append(announce)
    try:
        web.run_app(app, host=HOST, port=PORT, print=None)
    finally:
        worker.shutdown(wait=False, cancel_futures=True)
        if comfy["proc"]:
            cs.stop_server(comfy["proc"])


if __name__ == "__main__":
    main()
