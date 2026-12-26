"""图生视频 Demo（LTX-2.5）：上传一张图当第一帧，写一句描述，生成一段最长 5 秒、带声音的视频。

由 demo.py 挂在 http://127.0.0.1:7860/ltx/ 。模型是 Lightricks 官方的 LTX-2.5（22B 蒸馏版，int8），画面和声音一起生成。
节点和参数取自 ComfyUI 官方模板 video_ltx2_5_i2v，分两轮采样：
  1. 先在一半的宽高上跑 8 步，定下构图、动作和声音；
  2. 画面在潜空间里放大 2 倍，再跑 3 步补细节，最后分块解码成每秒 24 帧的视频。
和模板不同的地方：没有接提示词扩写（模板默认开着，要另外下载 5.2GB 的 gemma4_e2b），描述原样交给文本编码器。

2026-12-26 实测（RTX 4090 Laptop 16GB，5 秒 = 121 帧，种子 42）：模型已加载时 480p（512×768）54 秒、720p（768×1152）
78 秒；第一次含加载 109 秒。显存峰值约 15.9GB，64GB 内存最低剩 5.6GB。同一张图、同一句描述，比 MiniMax H3 快一倍，
人物、衣服和背景保持得好；但人会自己往镜头走（描述里没写），H3 站在原地，更听话。
"""
import asyncio
import io
import json
import math
import random
import time
import urllib.request
from pathlib import Path

from aiohttp import web
from PIL import Image, ImageOps

import clothes_swap as cs
import i2v as cli   # 只用它的通用部分：480p / 720p 的面积、mp4 参数、抽帧预览图、“一个工作流用了哪些模型文件”
from demos import common

NAME = "ltx"
JOBS_DIR = common.OUTPUTS / f"{NAME}_demo"
REPO = "Lightricks/LTX-2.5"
UNET = "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"
TEXT_ENCODER = "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors"
VIDEO_VAE = "ltx-2.5-video-vae-bf16.safetensors"
AUDIO_VAE = "ltx-2.5-audio-vae-bf16.safetensors"
UPSCALER = "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"
REQUIRED = [  # (加载节点, 参数, 文件, 在仓库里的目录 = ComfyUI\models 下的目录)
    ("UNETLoader", "unet_name", UNET, "diffusion_models"),
    ("CLIPLoader", "clip_name", TEXT_ENCODER, "text_encoders"),
    ("VAELoader", "vae_name", VIDEO_VAE, "vae"),
    ("VAELoader", "vae_name", AUDIO_VAE, "vae"),
    ("LatentUpscaleModelLoader", "model_name", UPSCALER, "latent_upscale_models"),
]
FPS = 24
MAX_SECONDS = 5
MAX_RATIO = 2.2      # 太宽或太高的图按这个比例居中裁剪，免得生成很窄的视频
STRIDE = 64          # 成片宽高取 64 的倍数：第一轮的宽高是一半，而视频 VAE 要 32 的倍数
SAVE = "75"          # SaveVideo 的节点编号，取结果用
# 蒸馏版固定的两轮步数（模板里的数值）：第一轮 8 步，第二轮 3 步
SIGMAS_1 = "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"
SIGMAS_2 = "0.85, 0.7250, 0.4219, 0.0"
NEGATIVE = "pc game, console game, video game, cartoon, childish, ugly"   # 模板里的那句；cfg 为 1 时不起作用

state = {"missing": [], "problem": None}  # 缺的文件 [(目录, 文件名)]；读不到模型列表时的原因


def check_prompt(text):
    """动的是照片里的人：裸露、脱衣、透视、内衣、性暗示和涉及未成年人的描述不处理。"""
    if common.PHOTO_PROMPT.search(text):
        raise cs.SwapError("这个描述涉及裸露、脱衣、透视、内衣或性暗示。图生视频动的是照片里的人，不处理这类请求")
    if common.MINOR_PROMPT.search(text):
        raise cs.SwapError("不处理涉及未成年人的描述，请改一下")


# ---------- 模型文件 ----------

def check_models():
    """看五个文件齐不齐。ComfyUI 每次都会重新列模型目录，所以下载完不用重启，刷新页面就行。"""
    lists, missing = {}, []
    for node_type, field, name, folder in REQUIRED:
        if node_type not in lists:
            lists[node_type] = cs.combo_options(cs.api(f"/object_info/{node_type}", timeout=120), node_type, field)
        if name not in lists[node_type]:
            missing.append((folder, name))
    state.update(missing=missing, problem=None)


def download_hint():
    return "缺少模型文件，在项目目录下运行：\n" + "\n".join(
        f"  .venv\\Scripts\\python.exe fetch_model.py {REPO} {folder}/{name} {folder}"
        for folder, name in state["missing"])


def prepare():
    """启动时调用一次，返回给控制台看的提示。"""
    try:
        check_models()
    except OSError as e:
        state["problem"] = f"读不到 ComfyUI 的模型列表：{e}"
    return state["problem"] or (download_hint() if state["missing"] else None)


async def refresh():
    """缺文件时再看一次（可能刚下载完）。ComfyUI 没开时保留原来的结果。"""
    if state["problem"] or state["missing"]:
        try:
            await asyncio.to_thread(check_models)
        except OSError:
            pass


def make_room():
    """ComfyUI 上一个跑完的任务用的不是 LTX 时，先请它卸掉所有模型、清空缓存，返回 True（要重新加载）。
    LTX 的主模型和文本编码器合起来约 37GB，和另一套大模型同时留在 64GB 的内存里会很挤。"""
    last = next(iter(cs.api("/history?max_items=1").values()), None)
    if last and {UNET, TEXT_ENCODER, VIDEO_VAE, AUDIO_VAE} <= cli.model_files(last["prompt"][2]):
        return False
    req = urllib.request.Request(cs.SERVER + "/free", headers={"Content-Type": "application/json"},
                                 data=json.dumps({"unload_models": True, "free_memory": True}).encode())
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=60):
        pass
    time.sleep(2)   # ComfyUI 空闲时才处理这个请求，等它处理完再提交任务
    return True


# ---------- 工作流 ----------

def video_size(width, height, resolution):
    """成片尺寸：按图片比例（太宽太高的先按 MAX_RATIO 裁），面积约等于 480p / 720p，宽高取最接近的 64 的倍数。"""
    ratio = min(max(width / height, 1 / MAX_RATIO), MAX_RATIO)
    h = math.sqrt(cli.AREAS[resolution] / ratio)
    return tuple(max(STRIDE, round(v / STRIDE) * STRIDE) for v in (h * ratio, h))


def frame_count(seconds):
    """LTX 的视频 VAE 每 8 帧压成 1 帧，帧数要是 8k+1：5 秒 = 121 帧。"""
    return round(seconds * FPS / 8) * 8 + 1


def build_nodes(image, prompt, width, height, length, seed):
    """API 格式的工作流，节点编号沿用官方模板里的编号。width、height 是成片的尺寸，要是 64 的倍数。"""
    n = {}
    cs.node(n, "384", "UNETLoader", "LTX-2.5 主模型（22B 蒸馏版，画面 + 声音）", unet_name=UNET, weight_dtype="default")
    cs.node(n, "387", "CLIPLoader", "文本编码器 Gemma 4 12B", clip_name=TEXT_ENCODER, type="ltxv", device="default")
    cs.node(n, "385", "VAELoader", "视频 VAE", vae_name=VIDEO_VAE)
    cs.node(n, "386", "VAELoader", "声音 VAE", vae_name=AUDIO_VAE)
    cs.node(n, "371", "LatentUpscaleModelLoader", "潜空间 2 倍放大模型", model_name=UPSCALER)

    cs.node(n, "364", "CLIPTextEncode", "描述：画面、动作、镜头、声音", clip=["387", 0], text=prompt)
    cs.node(n, "373", "CLIPTextEncode", "反向描述（cfg 1 时不起作用）", clip=["387", 0], text=NEGATIVE)
    cs.node(n, "365", "LTXVConditioning", "写入帧率", positive=["364", 0], negative=["373", 0], frame_rate=FPS)
    cs.node(n, "388", "LTXVDualCFGGuider", "引导：画面和声音的 cfg 都是 1", model=["384", 0], positive=["365", 0],
            negative=["365", 1], video_cfg=1.0, audio_cfg=1.0)
    cs.node(n, "352", "KSamplerSelect", "采样器（两轮共用）", sampler_name="euler_ancestral")

    cs.node(n, "395", "LoadImage", "起始帧", image=image)
    cs.node(n, "351", "ResizeImageMaskNode", "长边缩放到 1536", input=["395", 0], resize_type="scale longer dimension",
            scale_method="lanczos", **{"resize_type.longer_size": 1536})
    cs.node(n, "350", "LTXVPreprocess", "起始帧加一点视频压缩痕迹", image=["351", 0], img_compression=18)

    # 第一轮：一半的宽高，8 步，定下构图、动作和声音。起始帧按目标比例居中裁剪后放在第 0 帧
    cs.node(n, "356", "EmptyLTXVLatentVideo", "空白画面（一半宽高）", width=width // 2, height=height // 2,
            length=length, batch_size=1)
    cs.node(n, "357", "LTXVImgToVideoInplace", "第 0 帧放入起始帧（强度 0.7）", vae=["385", 0], image=["350", 0],
            latent=["356", 0], strength=0.7, bypass=False)
    cs.node(n, "366", "LTXVEmptyLatentAudio", "空白声音", audio_vae=["386", 0], frames_number=length, frame_rate=FPS,
            batch_size=1)
    cs.node(n, "377", "LTXVConcatAVLatent", "画面和声音合在一起", video_latent=["357", 0], audio_latent=["366", 0])
    cs.node(n, "339", "RandomNoise", "随机噪声", noise_seed=seed)
    cs.node(n, "397", "ManualSigmas", "第一轮：8 步", sigmas=SIGMAS_1)
    cs.node(n, "344", "SamplerCustomAdvanced", "第一轮采样", noise=["339", 0], guider=["388", 0], sampler=["352", 0],
            sigmas=["397", 0], latent_image=["377", 0])
    cs.node(n, "367", "LTXVSeparateAVLatent", "画面、声音分开", av_latent=["344", 0])

    # 第二轮：画面放大 2 倍，再跑 3 步补细节；声音接着第一轮的结果
    cs.node(n, "348", "LTXVLatentUpsampler", "画面在潜空间放大 2 倍", samples=["367", 0], upscale_model=["371", 0],
            vae=["385", 0])
    cs.node(n, "349", "LTXVImgToVideoInplace", "第 0 帧重新放入起始帧", vae=["385", 0], image=["350", 0],
            latent=["348", 0], strength=1.0, bypass=False)
    cs.node(n, "340", "LTXVConcatAVLatent", "再和声音合在一起", video_latent=["349", 0], audio_latent=["367", 1])
    cs.node(n, "338", "RandomNoise", "第二轮的噪声（模板固定用 42）", noise_seed=42)
    cs.node(n, "396", "ManualSigmas", "第二轮：3 步", sigmas=SIGMAS_2)
    cs.node(n, "368", "SamplerCustomAdvanced", "第二轮采样", noise=["338", 0], guider=["388", 0], sampler=["352", 0],
            sigmas=["396", 0], latent_image=["340", 0])
    cs.node(n, "369", "LTXVSeparateAVLatent", "画面、声音分开", av_latent=["368", 0])

    cs.node(n, "374", "VAEDecodeTiled", "分块解码画面", samples=["369", 0], vae=["385", 0], tile_size=512, overlap=64,
            temporal_size=64, temporal_overlap=16)
    cs.node(n, "358", "LTXVAudioVAEDecode", "解码声音", samples=["369", 1], audio_vae=["386", 0])
    cs.node(n, "370", "CreateVideo", f"合成视频（{FPS} 帧/秒）", images=["374", 0], audio=["358", 0], fps=FPS)
    cs.node(n, SAVE, "SaveVideo", "保存 mp4", video=["370", 0], filename_prefix=f"{NAME}_demo/result", **cli.MP4)
    return n


def process(job):
    """在显卡队列里处理一个任务（common.submit 负责状态和报错）。"""
    a = job["args"]
    common.ensure_server()
    job["stage"] = "准备模型"
    cold, eta = make_room(), "1 分半" if a["resolution"] == "720p" else "1 分钟"
    job["stage"] = "加载模型并生成（5 秒的视频约 2 分钟）" if cold else f"生成中（5 秒的视频约 {eta}）"
    nodes = build_nodes(cs.upload_image(job["input"]), a["prompt"], a["width"], a["height"], a["length"], job["seed"])
    outputs = cs.run(nodes, f"LTX-2.5 {job['id']}")
    job["stage"] = "整理结果"
    result = job["dir"] / "result.mp4"
    cs.fetch_output(outputs[SAVE]["images"][0], result)
    cli.frame_sheet(job["input"], result, a["width"], a["height"], job["dir"] / "frames.jpg", rate=FPS)
    job["files"].update(result=result.name, frames="frames.jpg")


# ---------- 网页接口 ----------

async def create_job(request):
    """网页提交的表单：检查参数、保存图片、排进队列，返回任务 id。"""
    await refresh()
    if state["problem"] or state["missing"]:
        return common.bad(state["problem"] or download_hint() + "\n下载完刷新本页即可。")
    form = await request.post()
    image = form.get("image")
    if not hasattr(image, "file"):
        return common.bad("请先选择一张图片")
    suffix = Path(image.filename or "").suffix.lower()
    if suffix not in cs.IMAGE_EXTS:
        return common.bad("只支持 png / jpg / webp / bmp 格式的图片")
    prompt = str(form.get("prompt", "")).strip()
    if not prompt:
        return common.bad("请描述画面里的人或物接下来怎么动")
    if len(prompt) > 2000:
        return common.bad("描述太长了，请控制在 2000 个字符以内")
    resolution = str(form.get("resolution") or "720p")   # 官方模板的默认大小
    if resolution not in cli.AREAS:
        return common.bad("不支持这个分辨率")
    try:
        check_prompt(prompt)
        seconds = min(max(float(form.get("seconds") or MAX_SECONDS), 1.0), MAX_SECONDS)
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

    width, height = video_size(width, height, resolution)
    length = frame_count(seconds)
    args = {"prompt": prompt, "resolution": resolution, "width": width, "height": height, "length": length}
    job = common.new_job(NAME, JOBS_DIR, args, seed)
    job["input"] = job["dir"] / f"input{suffix}"
    job["input"].write_bytes(data)
    job["files"]["input"] = job["input"].name
    common.submit(job, process)
    return web.json_response({"id": job["id"]})


async def job_status(request):
    job = common.own_job(request)
    a = job["args"]
    return common.status(job, prompt=a["prompt"], size=f"{a['width']}×{a['height']}", frames=a["length"],
                         seconds=round((a["length"] - 1) / FPS, 2), resolution=a["resolution"], fps=FPS)


async def info(request):
    """页面打开时取：能不能用，缺文件时显示下载命令。"""
    await refresh()
    return web.json_response({"ready": not (state["problem"] or state["missing"]), "problem": state["problem"],
                              "hint": download_hint() if state["missing"] else "", "max_seconds": MAX_SECONDS})


def make_app():
    return common.make_app(NAME, f"{NAME}.html", [web.post("/api/jobs", create_job),
                                                   web.get("/api/jobs/{job_id}", job_status),
                                                   web.get("/api/info", info)])
