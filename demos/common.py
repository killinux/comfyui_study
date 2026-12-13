"""三个网页 Demo 共用的部分：一个显卡任务队列、ComfyUI 的启动检查、任务状态和结果文件的接口。

每个 Demo 是一个 aiohttp 子应用，由 demo.py 挂在 /<名字>/ 下面。页面里的接口地址都写成相对路径
（api/jobs、files/...），所以同一个页面挂在哪个前缀下面都能用。
"""
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from aiohttp import web

import clothes_swap as cs

WEB_DIR = Path(__file__).resolve().parent / "web"
OUTPUTS = Path(__file__).resolve().parent.parent / "outputs"
KIND = web.AppKey("kind", str)

jobs = {}                                   # 任务 id -> 状态；三个 Demo 的任务都在这里，排队人数按全部任务算
worker = ThreadPoolExecutor(max_workers=1)  # 显卡一次只跑一个任务，三个 Demo 共用这一个队列
comfy = {"proc": None}                      # demo.py 自己启动的 ComfyUI，退出时一起关掉

# 涉及未成年人的描述一律不生成（文生图可以加载社区微调的成人模型，指令编辑改的是真人照片）
MINOR_PROMPT = re.compile(
    r"\b(child(ren)?|kids?|minors?|under[- ]?aged?|pre[- ]?teens?|tweens?|teen(s|agers?|aged?)?|toddlers?|infants?|newborns?"
    r"|school[- ]?(girl|boy|kid|child(ren)?)s?|(little|young|small) (girl|boy)s?|lolis?|lolita|lolicon|shotas?|shotacon"
    r"|jailbait|jk|kindergarten(er)?s?|(elementary|primary|middle|junior high|high)[- ]school(er)?s?"
    r"|bab(y|ies)(?! (blue|pink))"
    r"|(?:[1-9]|1[0-7])\s*[- ]?\s*(?:yo|y/o|yrs?[- ]?old|years?[- ]?old))\b"
    r"|儿童|孩童|小孩|(?<![女男])孩子|未成年|幼女|幼童|幼儿|幼齿|萝莉|蘿莉|正太|小学生|初中生|中学生|高中生|少女|少年|女童|男童|婴儿|宝宝|童颜"
    r"|(?<![\d一二三四五六七八九十])(?:[1-9]|1[0-7]|[一二三四五六七八九十]|十[一二三四五六七])\s*岁",
    re.IGNORECASE)


def ensure_server():
    """ComfyUI 没在运行就启动它（比如被 stop_comfyui.bat 关掉了）。每个任务开始前都看一眼。"""
    if not cs.server_up():
        comfy["proc"] = cs.start_server()


def new_job(kind, out_dir, args, seed, **extra):
    """建任务目录并登记，返回任务；调用方再用 submit() 排进显卡队列。"""
    job_id = uuid.uuid4().hex[:12]
    job_dir = out_dir / job_id
    job_dir.mkdir(parents=True)
    job = {"id": job_id, "kind": kind, "status": "queued", "stage": "排队中", "created": time.time(),
           "dir": job_dir, "args": args, "seed": seed, "files": {}, "error": None, **extra}
    jobs[job_id] = job
    return job


def submit(job, process):
    """在显卡队列里运行 process(job)。任何异常都写进任务，网页上能看到，任务不会一直停在“运行中”。"""
    def run():
        job.update(status="running", started=time.time())
        try:
            process(job)
            job.update(status="done", stage="完成")
        except Exception as e:
            job.update(status="error", error=str(e) if isinstance(e, cs.SwapError) else f"{type(e).__name__}: {e}")
        finally:
            job["finished"] = time.time()
    worker.submit(run)


def own_job(request):
    """URL 里的任务，且必须属于当前这个 Demo。"""
    job = jobs.get(request.match_info["job_id"])
    if not job or job["kind"] != request.app[KIND]:
        raise web.HTTPNotFound()
    return job


def status(job, **extra):
    """各 Demo 状态接口的公共字段；文件地址是相对路径，跟着页面所在的前缀走。"""
    ahead = sum(1 for j in jobs.values() if j["status"] in ("queued", "running") and j["created"] < job["created"])
    started = job.get("started")
    elapsed = ((job.get("finished") or time.time()) - started) if started else 0
    return web.json_response({
        "status": job["status"], "stage": job["stage"], "error": job["error"],
        "ahead": ahead if job["status"] == "queued" else 0, "elapsed": round(elapsed), "seed": job["seed"],
        "files": {key: f"files/{job['id']}/{name}" for key, name in job["files"].items()}, **extra,
    })


async def job_file(request):
    job = own_job(request)
    name = request.match_info["name"]
    if name not in job["files"].values():  # 只提供这个任务自己的文件
        raise web.HTTPNotFound()
    return web.FileResponse(job["dir"] / name)


def bad(message):
    return web.json_response({"error": message}, status=400)


def make_app(kind, page, routes):
    """一个 Demo 的子应用：页面、任务接口和结果文件。"""
    async def index(request):
        # no-cache：浏览器每次都要确认页面有没有变，改了 demos/web 里的页面之后刷新一下就是新页面
        return web.FileResponse(WEB_DIR / page, headers={"Cache-Control": "no-cache"})

    app = web.Application()
    app[KIND] = kind
    app.add_routes([web.get("/", index), web.get("/files/{job_id}/{name}", job_file), *routes])
    return app
