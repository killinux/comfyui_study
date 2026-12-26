"""图生视频 Demo：上传一张图当第一帧，写一句动作描述，生成一段最长 5 秒的视频。可选五个模型 / 设置：
Wan2.2 I2V 官方版 + 4 步加速 LoRA（默认）、Wan2.2 Rapid Mega v12（社区合并版）、官方原版 20 步，
以及 MiniMax H3 官方版（带声音，8 步加速 / 原版 20 步）。

由 demo.py 挂在 http://127.0.0.1:7860/i2v/ 。工作流和命令行版 i2v.py 是同一套，模型表、工作流、尺寸、帧数、
预览图、描述检查和“换模型前先腾内存”都直接用它的（各模型怎么生成见 i2v.py 开头）：
  - 官方版：高噪、低噪两个 14B 模型接力采样，WanImageToVideo 给第 0 帧，4 步 euler（或原版 20 步、cfg 3.5）；
  - Mega：一个 checkpoint，VACE 方式给第 0 帧，4 步、dpmpp_sde / beta、shift 8；
  - H3：画面和声音一起生成，每秒 24 帧，宽高取 32 的倍数，帧数和尺寸的算法也在 i2v.py 里。

缺哪个模型文件，页面上就显示对应的 fetch_model.py 下载命令，下载完刷新页面就能选。
"""
import asyncio
import io
import random
from pathlib import Path

from aiohttp import web
from PIL import Image, ImageOps

import clothes_swap as cs
import i2v as cli   # 项目根目录的命令行版：模型表、工作流、尺寸、帧数、预览图和描述检查都用它的
from demos import common

NAME = "i2v"
JOBS_DIR = common.OUTPUTS / f"{NAME}_demo"
MAX_SECONDS = 5      # 一次生成 81 帧（约 5 秒），再长效果和显存都顶不住
MAX_RATIO = 2.2      # 太宽或太高的图按这个比例居中裁剪，免得生成很窄的视频
state = {"missing": {}, "problem": None}  # 每个模型缺的文件；读不到模型列表时的原因


def check_models():
    """看每个模型的文件齐不齐。ComfyUI 每次都会重新列模型目录，所以下载完不用重启，刷新页面就行。"""
    lists = {}
    state["missing"] = {key: cli.missing_files(m, lists) for key, m in cli.MODELS.items()}
    state["problem"] = None


def prepare():
    """启动时调用一次，返回给控制台看的提示。缺模型不锁页面：缺文件的模型显示下载命令，其他模型照常能用。"""
    try:
        check_models()
    except OSError as e:
        state["problem"] = f"读不到 ComfyUI 的模型列表：{e}"
        return state["problem"]
    missing = [m["label"] for key, m in cli.MODELS.items() if state["missing"][key]]
    return f"{'、'.join(missing)} 缺模型文件（页面上有下载命令）" if missing else None


async def refresh():
    """有模型缺文件时再看一次（可能刚下载完）。ComfyUI 没开时保留原来的结果。"""
    if state["problem"] or any(state["missing"].values()):
        try:
            await asyncio.to_thread(check_models)
        except OSError:
            pass


def video_size(width, height, resolution, m):
    """视频尺寸：按图片比例（太宽太高的先按 MAX_RATIO 裁），面积约等于 480p / 720p，宽高取 16 的倍数（H3 取 32）。"""
    ratio = min(max(width / height, 1 / MAX_RATIO), MAX_RATIO)
    return cli.work_size(ratio, 1, cli.AREAS[resolution], m.get("multiple", 16))


def process(job):
    """在显卡队列里处理一个任务（common.submit 负责状态和报错）。"""
    a = job["args"]
    m = cli.MODELS[a["model"]]
    common.ensure_server()
    # 上一个跑完的任务用的就是这套模型时直接生成；否则先请 ComfyUI 卸掉所有模型、清空缓存（换装用的 SAM3、
    # 另一个图生视频模型），不让两套大模型同时占着内存和显存。原因见 i2v.py 的 make_room()
    job["stage"] = "准备模型"
    cold = cli.make_room(m)
    job["stage"] = f"加载模型并生成（{m['load']}）" if cold else f"生成中（{m['eta']}）"
    opts = cli.settings(a["model"], a["prompt"], steps=a["steps"])
    nodes = cli.build_nodes(cs.upload_image(job["input"]), opts, a["width"], a["height"], a["length"], job["seed"])
    outputs = cs.run(nodes, f"图生视频 {job['id']}")
    job["stage"] = "整理结果"
    result = job["dir"] / "result.mp4"
    cs.fetch_output(outputs[cli.SAVE]["images"][0], result)
    cli.frame_sheet(job["input"], result, a["width"], a["height"], job["dir"] / "frames.jpg", rate=cli.fps(m))
    job["files"].update(result=result.name, frames="frames.jpg")


async def create_job(request):
    """网页提交的表单：检查参数、保存图片、排进队列，返回任务 id。"""
    await refresh()
    if state["problem"]:
        return common.bad(state["problem"])
    form = await request.post()
    model = str(form.get("model") or next(iter(cli.MODELS)))
    if model not in cli.MODELS:
        return common.bad("没有这个模型")
    if state["missing"].get(model):
        return common.bad(cli.download_hint(state["missing"][model]) + "\n下载完刷新本页即可。")
    m = cli.MODELS[model]
    image = form.get("image")
    if not hasattr(image, "file"):
        return common.bad("请先选择一张图片")
    suffix = Path(image.filename or "").suffix.lower()
    if suffix not in cs.IMAGE_EXTS:
        return common.bad("只支持 png / jpg / webp / bmp 格式的图片")
    prompt = str(form.get("prompt", "")).strip()
    if not prompt:
        return common.bad("请描述画面里的人或物接下来怎么动")
    if len(prompt) > 1000:
        return common.bad("描述太长了，请控制在 1000 个字符以内")
    try:
        #cli.check_prompt(prompt)   # 动的是照片里的人：规则和视频换装相同
        seconds = min(max(float(form.get("seconds") or MAX_SECONDS), 1.0), MAX_SECONDS)
        resolution = form.get("resolution") if form.get("resolution") in m["resolutions"] else m["resolutions"][0]
        steps = min(max(int(form.get("steps") or m["steps"]), 2), 40)   # 官方版两个模型各分一半，至少 2 步
        seed = int(form["seed"]) if str(form.get("seed", "")).strip() else random.randrange(2**32)
        if not 0 <= seed < 2**64:
            raise ValueError
    except cs.SwapError as e:
        return common.bad(str(e))
    except ValueError:
        return common.bad("数字格式不对")
    data = image.file.read()
    try:  # 先检查图片再建任务，坏文件不会在队列里留下一个永远不跑的任务
        with Image.open(io.BytesIO(data)) as im:
            width, height = ImageOps.exif_transpose(im).size
    except Exception:
        return common.bad("这个文件不是能识别的图片")

    width, height = video_size(width, height, resolution, m)
    length = cli.frame_count(seconds, m)
    args = {"model": model, "prompt": prompt, "resolution": resolution, "steps": steps, "width": width,
            "height": height, "length": length, "seconds": round((length - 1) / cli.fps(m), 2)}
    job = common.new_job(NAME, JOBS_DIR, args, seed)
    job["input"] = job["dir"] / f"input{suffix}"
    job["input"].write_bytes(data)
    job["files"]["input"] = job["input"].name
    common.submit(job, process)
    return web.json_response({"id": job["id"]})


async def job_status(request):
    job = common.own_job(request)
    a = job["args"]
    m = cli.MODELS[a["model"]]
    return common.status(job, prompt=a["prompt"], model=m["label"], short=m["short"], model_key=a["model"],
                         size=f"{a['width']}×{a['height']}", frames=a["length"], seconds=a["seconds"],
                         steps=a["steps"], resolution=a["resolution"], fps=cli.fps(m),
                         audio=m.get("kind") == "h3")


async def info(request):
    """页面打开时取：有哪些模型、哪些能用（缺文件的显示下载命令）、最长几秒。"""
    await refresh()
    return web.json_response({
        "problem": state["problem"], "max_seconds": MAX_SECONDS,
        "models": [{"key": key, "label": m["label"], "note": m["note"], "eta": m["eta"], "steps": m["steps"],
                    "resolutions": m["resolutions"], "ready": key in state["missing"] and not state["missing"][key],
                    "hint": cli.download_hint(state["missing"][key]) if state["missing"].get(key) else ""}
                   for key, m in cli.MODELS.items()],
    })


def make_app():
    return common.make_app(NAME, f"{NAME}.html", [web.post("/api/jobs", create_job),
                                                   web.get("/api/jobs/{job_id}", job_status),
                                                   web.get("/api/info", info)])
