"""文生图 Demo：写一句描述，用 FLUX.1 一体化 checkpoint 在本机生成图片。

由 demo.py 挂在 http://127.0.0.1:7860/t2i/ （双击 run_demo.bat 启动）。
这个 Demo 只做文生图：不接收照片，也不经过换装流水线。出图流程和命令行版 flux_demo.py 相同（共用 build_nodes）。
和其他 Demo 轮流用时 ComfyUI 要来回换模型，每次切换后的第一张图会慢一些。
"""
import asyncio
import random

from aiohttp import web

import clothes_swap as cs
import flux_demo as fd
from demos import common

JOBS_DIR = common.OUTPUTS / "t2i_demo"
SIZES = {"832x1216", "1216x832", "1024x1024"}
NO_CHECKPOINT = ("ComfyUI\\models\\checkpoints\\ 里没有 FLUX 的一体化 checkpoint（文件名里要带 flux）。"
                 "把模型文件放进去，再刷新这个页面")

state = {"ckpts": []}  # 可选的模型文件


def check_prompt(text):
    # 这里可以加载社区微调的模型，其中有些会生成成人内容，所以涉及未成年人的描述一律不生成
    if common.MINOR_PROMPT.search(text):
        raise cs.SwapError("这个 Demo 不生成涉及未成年人的图像，请改一下描述")


def flux_checkpoints():
    info = cs.api("/object_info/CheckpointLoaderSimple", timeout=120)
    return [c for c in cs.combo_options(info, "CheckpointLoaderSimple", "ckpt_name") if "flux" in c.lower()]


def prepare():
    """启动时读一次模型列表；没有可用的模型时返回提示（页面刷新时会重新读）。"""
    try:
        state["ckpts"] = flux_checkpoints()
    except OSError as e:
        return f"读不到 ComfyUI 的模型列表：{e}"
    return None if state["ckpts"] else NO_CHECKPOINT


def process(job):
    """在显卡队列里处理一个任务（common.submit 负责状态和报错）。"""
    job["stage"] = "生成中"
    a = job["args"]
    common.ensure_server()
    nodes = fd.build_nodes(a["ckpt"], a["prompt"], a["width"], a["height"], job["seed"], a["steps"], a["guidance"])
    outputs = cs.run(nodes, f"文生图 {job['id']}")
    dest = job["dir"] / "result.png"
    cs.fetch_output(outputs["8"]["images"][0], dest)
    job["files"]["result"] = dest.name


async def models(request):
    try:
        state["ckpts"] = await asyncio.to_thread(flux_checkpoints)
    except OSError:
        pass  # ComfyUI 一时没回应（比如正在加载模型），先用上次查到的列表
    return web.json_response({"checkpoints": state["ckpts"]})


async def create_job(request):
    form = await request.post()
    prompt = str(form.get("prompt", "")).strip()
    if not prompt:
        return common.bad("请先写一句描述")
    if len(prompt) > 2000:
        return common.bad("描述太长了，请控制在 2000 个字符以内")
    size = str(form.get("size") or "832x1216").lower()
    if size not in SIZES:
        return common.bad("不支持这个尺寸")
    if not state["ckpts"]:
        return common.bad(NO_CHECKPOINT)
    ckpt = str(form.get("ckpt") or "").strip() or state["ckpts"][0]
    if ckpt not in state["ckpts"]:
        return common.bad("没有找到这个模型文件，刷新页面重新选一下")
    try:
        check_prompt(prompt)
        steps = min(max(int(form.get("steps") or 20), 4), 50)
        guidance = min(max(float(form.get("guidance") or 3.5), 1.0), 10.0)
        seed = int(form["seed"]) if str(form.get("seed", "")).strip() else random.randrange(2**32)
    except cs.SwapError as e:
        return common.bad(str(e))
    except ValueError:
        return common.bad("高级设置里的数字格式不对")

    width, height = (int(v) for v in size.split("x"))
    args = {"prompt": prompt, "ckpt": ckpt, "width": width, "height": height, "steps": steps, "guidance": guidance}
    job = common.new_job("t2i", JOBS_DIR, args, seed)
    common.submit(job, process)
    return web.json_response({"id": job["id"]})


async def job_status(request):
    job = common.own_job(request)
    a = job["args"]
    return common.status(job, prompt=a["prompt"], size=f"{a['width']}×{a['height']}", steps=a["steps"])


def make_app():
    return common.make_app("t2i", "t2i.html", [web.get("/api/models", models), web.post("/api/jobs", create_job),
                                               web.get("/api/jobs/{job_id}", job_status)])
