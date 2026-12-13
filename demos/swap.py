"""换装 Demo：上传一张人物照片，选要换的衣物、写一句新衣服的描述，自动换装。

由 demo.py 挂在 http://127.0.0.1:7860/swap/ （双击 run_demo.bat 启动）。
换装流程和命令行版 clothes_swap.py 完全相同（共用 swap_one）。
"""
import io
import random
import types
from pathlib import Path

from aiohttp import web
from PIL import Image

import clothes_swap as cs
from demos import common, edit

JOBS_DIR = common.OUTPUTS / "web_demo"
state = {"info": None, "warm": False, "problem": None}  # /object_info；FLUX 是否已经加载过；缺模型时的提示


def prepare():
    """启动时检查换装要用的模型，缺了就记下提示，提交任务时显示给用户。"""
    try:
        state["info"] = cs.api("/object_info", timeout=120)
        cs.check_models(state["info"])
    except (cs.SwapError, OSError) as e:
        state["problem"] = str(e)
    return state["problem"]


def process(job):
    """在显卡队列里处理一个任务（common.submit 负责状态和报错），网页轮询读取。"""
    job["stage"] = "识别衣物"
    a = job["args"]

    def on_mask(out):
        job["coverage"] = out["coverage"]
        job["files"]["mask"] = out["mask"].name
        if out["coverage"] and not a.mask_only:
            job["stage"] = "重绘 + 细节修复"

    common.ensure_server()
    out = cs.swap_one(job["input"], a, job["seed"], job["dir"], state["info"], on_mask=on_mask)
    if out["coverage"] == 0:
        raise cs.SwapError(f"没有识别到“{a.target}”。换一个衣物类型，或者在高级设置里调低识别阈值")
    for key in ("result", "compare"):
        if out[key]:
            job["files"][key] = out[key].name
    if not a.mask_only:
        state["warm"] = True


async def create_job(request):
    bad = common.bad
    if state["problem"]:
        return bad(state["problem"])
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
        if not mask_only:  # 换装改的也是真人照片，用和指令编辑同一套检查（clothes_swap.check_prompt 已经删了）
            edit.check_prompt(prompt)
        seed = int(form["seed"]) if form.get("seed", "").strip() else random.randrange(2**32)
        grow = min(max(int(form.get("grow") or 16), 0), 128)
        feather = min(max(int(form.get("feather") or 24), 1), 31)
        threshold = min(max(float(form.get("threshold") or 0.5), 0.05), 0.95)
    except cs.SwapError as e:
        return bad(str(e))
    except ValueError:
        return bad("高级设置里的数字格式不对")

    data = image.file.read()
    try:  # 先检查图片再建任务，坏文件不会在队列里留下一个永远不跑的任务
        with Image.open(io.BytesIO(data)) as im:
            im.verify()
    except Exception:
        return bad("这个文件不是能识别的图片")

    args = types.SimpleNamespace(target=target, prompt=prompt, mask_only=mask_only, threshold=threshold,
                                 grow=grow, feather=feather, megapixels=1.0, guidance=5.0, fp8=False,
                                 steps=20, refine_denoise=0.35)
    job = common.new_job("swap", JOBS_DIR, args, seed, coverage=None)
    job["input"] = job["dir"] / f"input{suffix}"
    job["input"].write_bytes(data)
    job["files"]["input"] = job["input"].name
    common.submit(job, process)
    return web.json_response({"id": job["id"]})


async def job_status(request):
    job = common.own_job(request)
    return common.status(job, coverage=job["coverage"], mask_only=job["args"].mask_only, warm=state["warm"])


def make_app():
    return common.make_app("swap", "swap.html", [web.post("/api/jobs", create_job),
                                                 web.get("/api/jobs/{job_id}", job_status)])
