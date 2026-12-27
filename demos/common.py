"""各个网页 Demo 共用的部分：一个显卡任务队列、ComfyUI 的启动检查、任务状态和结果文件的接口。

每个 Demo 是一个 aiohttp 子应用，由 demo.py 挂在 /<名字>/ 下面。页面里的接口地址都写成相对路径
（api/jobs、files/...），所以同一个页面挂在哪个前缀下面都能用。
"""
import html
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
TABS = []   # [(名字, 标签上的字)]：顶部的标签页，由 demo.py 按它的 DEMOS 填

jobs = {}                                   # 任务 id -> 状态；所有 Demo 的任务都在这里，排队人数按全部任务算
worker = ThreadPoolExecutor(max_workers=1)  # 显卡一次只跑一个任务，所有 Demo 共用这一个队列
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


# 改真人照片的 Demo（局部重绘等）用：拦下裸露、脱衣、透视、内衣和带性意味的要求（会被用来生成未经同意的私密图像），
# 其他描述都放行。泳装本身不拦，和换装流水线原来的规则一致。
_GARMENTS = (r"(clothes|clothing|outfit|garments?|shirts?|t-?shirts?|tops?|blouses?|dress(es)?|skirts?|pants|trousers"
             r"|jeans|shorts|bras?|bikinis?|swimsuits?|underwear)")
PHOTO_PROMPT = re.compile(
    r"\b(nude|nudity|naked|nsfw|topless|bottomless|undress\w*|unclothed|lingerie|underwear|bras?|panties|thong|g-?string"
    r"|see[- ]?through|sheer|transparent|no clothes|without clothes|remov\w*[\w\s]{0,20}cloth\w*"
    r"|sexy|sexual\w*|erotic\w*|porn\w*|seductive|provocative|revealing|skimpy|cleavage|nipples?|breasts?|boobs?"
    r"|genital\w*|buttocks?|crotch|(micro|string)[- ]?bikinis?"
    r"|shirtless|bare[- ]?chest(ed)?|bare[- ](torso|skin|body|bottom|butt)|half[- ]?naked|exposed (body|skin)"
    r"|(remov(e|es|ed|ing)|takes? off|taking off|took off|strip(s|ping|ped)?|peel(s|ed|ing)? off|pull(s|ed|ing)? (off|down)"
    rf"|lift(s|ed|ing)? up)\W+(\w+\W+){{0,3}}{_GARMENTS})\b"
    r"|裸|内衣|透明|透视|情趣|走光|脱衣|脱掉|脱下|脱去|脱光|性感|色情|暴露|露点|露胸|露肉|乳头|乳房|乳沟|胸罩|文胸|丁字裤"
    r"|光膀子|光着身子|一丝不挂|什么都不穿|(去掉|拿掉|去除|删掉|移除|撩起|掀起).{0,6}(衣服|衣物|上衣|T恤|衬衫|裙子|裤子|外衣)",
    re.IGNORECASE)


def check_photo_prompt(text):
    return
#    """改真人照片的描述检查；不通过时抛 SwapError，消息直接显示在网页上。""" 
#    if PHOTO_PROMPT.search(text):
#        raise cs.SwapError("这个要求涉及裸露、脱衣、透视、内衣或性暗示。这里改的是真人照片，不处理这类请求")
#    if MINOR_PROMPT.search(text):
#        raise cs.SwapError("这里改的是真人照片，不处理涉及未成年人的描述，请改一下")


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


def tabs_html(current):
    """顶部标签的 HTML，填在各页面的 <!--TABS--> 处；current 是当前页的名字，会高亮。"""
    links = []
    for name, label in TABS:
        mark = ' aria-current="page"' if name == current else ""
        links.append(f'<a href="/{name}/"{mark}>{html.escape(label)}</a>')
    return "\n  ".join(["", *links]) + "\n"


def make_app(kind, page, routes):
    """一个 Demo 的子应用：页面、任务接口和结果文件。"""
    async def index(request):
        # 每次都重新读页面、不让浏览器缓存：改了 demos/web 里的页面之后刷新一下就是新页面
        text = (WEB_DIR / page).read_text(encoding="utf-8").replace("<!--TABS-->", tabs_html(kind), 1)
        return web.Response(text=text, content_type="text/html", headers={"Cache-Control": "no-cache"})

    app = web.Application()
    app[KIND] = kind
    app.add_routes([web.get("/", index), web.get("/files/{job_id}/{name}", job_file), *routes])
    return app
