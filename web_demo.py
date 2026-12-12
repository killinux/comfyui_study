"""换装网页 Demo：上传一张人物照片，选要换的衣物、写一句新衣服的描述，自动换装。

在 E:\\code\\othercode\\comfyui_study 下运行（或者双击 run_web_demo.bat）：
    .venv\\Scripts\\python.exe web_demo.py
浏览器会自动打开 http://127.0.0.1:7860 。ComfyUI 没开的话会在后台自动启动，关掉本程序时一起关闭。
换装流程和命令行版 clothes_swap.py 完全相同（共用 swap_one）。加 --no-browser 则不自动打开浏览器。
"""
import random
import sys
import threading
import time
import types
import uuid
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from aiohttp import web
from PIL import Image

import clothes_swap as cs

ROOT = Path(__file__).resolve().parent
PAGE = ROOT / "web" / "index.html"
JOBS_DIR = ROOT / "outputs" / "web_demo"
HOST, PORT = "127.0.0.1", 7860

jobs = {}                                   # 任务 id -> 状态
worker = ThreadPoolExecutor(max_workers=1)  # 显卡一次只跑一个任务，其余排队
comfy = {"info": None, "warm": False}       # /object_info；FLUX 是否已经加载过


def process(job):
    """在后台线程里处理一个任务，状态写回 job，网页轮询读取。"""
    job.update(status="running", stage="识别衣物", started=time.time())
    a = job["args"]

    def on_mask(out):
        job["coverage"] = out["coverage"]
        job["files"]["mask"] = out["mask"].name
        if out["coverage"] and not a.mask_only:
            job["stage"] = "重绘 + 细节修复"

    try:
        out = cs.swap_one(job["input"], a, job["seed"], job["dir"], comfy["info"], on_mask=on_mask)
        if out["coverage"] == 0:
            raise cs.SwapError(f"没有识别到“{a.target}”。换一个衣物类型，或者在高级设置里调低识别阈值")
        for key in ("result", "compare"):
            if out[key]:
                job["files"][key] = out[key].name
        if not a.mask_only:
            comfy["warm"] = True
        job.update(status="done", stage="完成")
    except Exception as e:  # 任何错误都要在网页上显示出来，不能让任务一直停在“运行中”
        job.update(status="error", error=str(e) if isinstance(e, cs.SwapError) else f"{type(e).__name__}: {e}")
    finally:
        job["finished"] = time.time()


def bad(message):
    return web.json_response({"error": message}, status=400)


async def index(request):
    # no-cache：浏览器每次都要确认页面有没有变，改了 web/index.html 之后刷新一下就是新页面
    return web.FileResponse(PAGE, headers={"Cache-Control": "no-cache"})


async def create_job(request):
    form = await request.post()
    image = form.get("image")
    if not hasattr(image, "file"):
        return bad("请先选择一张照片")
    suffix = Path(image.filename or "").suffix.lower()
    if suffix not in cs.IMAGE_EXTS:
        return bad("只支持 png / jpg / webp / bmp 格式的图片")
    target = form.get("target", "").strip()
    prompt = form.get("prompt", "").strip()
    mask_only = form.get("mask_only") == "1"
    if not target:
        return bad("请选择或填写要换的衣物")
    if not (prompt or mask_only):
        return bad("请描述新衣服")
    try:
        if not mask_only:
            cs.check_prompt(prompt)
        seed = int(form["seed"]) if form.get("seed", "").strip() else random.randrange(2**32)
        grow = min(max(int(form.get("grow") or 16), 0), 128)
        feather = min(max(int(form.get("feather") or 24), 1), 31)
        threshold = min(max(float(form.get("threshold") or 0.5), 0.05), 0.95)
    except cs.SwapError as e:
        return bad(str(e))
    except ValueError:
        return bad("高级设置里的数字格式不对")

    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True)
    input_path = job_dir / f"input{suffix}"
    input_path.write_bytes(image.file.read())
    try:
        with Image.open(input_path) as im:
            im.verify()
    except Exception:
        return bad("这个文件不是能识别的图片")

    args = types.SimpleNamespace(target=target, prompt=prompt, mask_only=mask_only, threshold=threshold,
                                 grow=grow, feather=feather, megapixels=1.0, guidance=5.0, fp8=False,
                                 steps=20, refine_denoise=0.35)
    jobs[job_id] = {"id": job_id, "status": "queued", "stage": "排队中", "created": time.time(), "dir": job_dir,
                    "input": input_path, "args": args, "seed": seed, "files": {"input": input_path.name},
                    "coverage": None, "error": None}
    worker.submit(process, jobs[job_id])
    return web.json_response({"id": job_id})


async def job_status(request):
    job = jobs.get(request.match_info["job_id"])
    if not job:
        raise web.HTTPNotFound()
    ahead = sum(1 for j in jobs.values() if j["status"] in ("queued", "running") and j["created"] < job["created"])
    started = job.get("started")
    elapsed = ((job.get("finished") or time.time()) - started) if started else 0
    return web.json_response({
        "status": job["status"], "stage": job["stage"], "error": job["error"],
        "ahead": ahead if job["status"] == "queued" else 0, "elapsed": round(elapsed),
        "seed": job["seed"], "coverage": job["coverage"], "mask_only": job["args"].mask_only, "warm": comfy["warm"],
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
    proc = None
    try:
        proc = None if cs.server_up() else cs.start_server()
        comfy["info"] = cs.api("/object_info", timeout=120)
        cs.check_models(comfy["info"])
    except cs.SwapError as e:
        if proc:
            cs.stop_server(proc)
        sys.exit(str(e))

    app = web.Application(client_max_size=30 * 1024 * 1024)
    app.add_routes([web.get("/", index), web.post("/api/jobs", create_job),
                    web.get("/api/jobs/{job_id}", job_status), web.get("/files/{job_id}/{name}", job_file)])
    url = f"http://{HOST}:{PORT}"

    async def announce(_app):
        print(f"换装 Demo 已启动：{url}（按 Ctrl+C 或关掉窗口退出）", flush=True)
        if "--no-browser" not in sys.argv:
            threading.Timer(1.0, webbrowser.open, [url]).start()

    app.on_startup.append(announce)
    try:
        web.run_app(app, host=HOST, port=PORT, print=None)
    finally:
        worker.shutdown(wait=False, cancel_futures=True)
        if proc:
            cs.stop_server(proc)


if __name__ == "__main__":
    main()
