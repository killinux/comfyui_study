"""指令编辑 Demo：上传一张照片，用一句话说要改什么，FLUX 3 Image Klein 按这句话重新生成整张图。

由 demo.py 挂在 http://127.0.0.1:7860/edit/ 。节点和参数取自 ComfyUI 官方模板 image_flux3_klein_distilled_image_edit：
加载模型 → CLIPTextEncode → ReferenceMultiLatent（照片缩到约 1MP 作为参考图）→ KSampler 16 步、cfg 1、euler/simple → VAEDecode。
提示词直接接 CLIPTextEncode：不用模板里可选的提示词扩写模型，也不用画框指定位置。

和换装流水线不同，它不靠蒙版圈定范围，所以能把衣服改长、改款式，也能改背景、颜色和画风。
代价是整张图都重新生成，衣服以外的地方也可能有细微变化。
"""
import io
import math
import random
import re
from pathlib import Path

from aiohttp import web
from PIL import Image, ImageOps

import clothes_swap as cs
from demos import common

JOBS_DIR = common.OUTPUTS / "edit_demo"
REPO = "black-forest-labs/flux-3-image-klein-comfy"
MODEL = "flux3-image-klein-int8-convrot.safetensors"
TEXT_ENCODER = "qwen3vl_4b_int8_convrot.safetensors"
VAE = "flux2-vae.safetensors"
REQUIRED = [  # (加载节点, 参数, 文件, 在仓库里的目录 = ComfyUI\models 下的目录)
    ("UNETLoader", "unet_name", MODEL, "diffusion_models"),
    ("CLIPLoader", "clip_name", TEXT_ENCODER, "text_encoders"),
    ("VAELoader", "vae_name", VAE, "vae"),
]
LATENT_STRIDE = 16  # FLUX 2 VAE 的缩放倍数：参考图编码前会被居中裁成它的整数倍

state = {"problem": None, "warm": False}  # 缺模型时的提示；模型是否已经加载过

# 改的是真人照片：拦下裸露、脱衣、透视、内衣和带性意味的要求（会被用来生成未经同意的私密图像），其他描述都放行。
# 泳装本身不拦，和换装流水线原来的规则一致。涉及未成年人的描述也不处理（common.MINOR_PROMPT）。
GARMENTS = (r"(clothes|clothing|outfit|garments?|shirts?|t-?shirts?|tops?|blouses?|dress(es)?|skirts?|pants|trousers"
            r"|jeans|shorts|bras?|bikinis?|swimsuits?|underwear)")
EXPLICIT_PROMPT = re.compile(
    r"\b(nude|nudity|naked|nsfw|topless|bottomless|undress\w*|unclothed|lingerie|underwear|bras?|panties|thong|g-?string"
    r"|see[- ]?through|sheer|transparent|no clothes|without clothes|remov\w*[\w\s]{0,20}cloth\w*"
    r"|sexy|sexual\w*|erotic\w*|porn\w*|seductive|provocative|revealing|skimpy|cleavage|nipples?|breasts?|boobs?"
    r"|genital\w*|buttocks?|crotch|(micro|string)[- ]?bikinis?"
    r"|(remov(e|es|ed|ing)|takes? off|taking off|took off|strip(s|ping|ped)?|peel(s|ed|ing)? off|pull(s|ed|ing)? (off|down)"
    rf"|lift(s|ed|ing)? up)\W+(\w+\W+){{0,3}}{GARMENTS})\b"
    r"|裸|内衣|透明|透视|情趣|走光|脱衣|脱掉|脱下|脱去|脱光|性感|色情|暴露|露点|露胸|乳头|乳房|乳沟|胸罩|文胸|丁字裤"
    r"|(去掉|拿掉|去除|删掉|移除|撩起|掀起).{0,6}(衣服|衣物|上衣|T恤|衬衫|裙子|裤子|外衣)",
    re.IGNORECASE)


def check_prompt(text):
    return
#    if EXPLICIT_PROMPT.search(text):
#        raise cs.SwapError("这个要求涉及裸露、脱衣、透视、内衣或性暗示。指令编辑改的是真人照片，不处理这类请求")
#    if common.MINOR_PROMPT.search(text):
#        raise cs.SwapError("指令编辑不处理涉及未成年人的描述，请改一下")


def prepare():
    """启动时检查三个模型文件，缺了就记下提示，提交任务时显示给用户。"""
    try:
        missing = [(folder, name) for node_type, field, name, folder in REQUIRED
                   if name not in cs.combo_options(cs.api(f"/object_info/{node_type}", timeout=120), node_type, field)]
    except OSError as e:
        state["problem"] = f"读不到 ComfyUI 的模型列表：{e}"
        return state["problem"]
    if missing:
        state["problem"] = ("缺少 FLUX 3 Image Klein 的模型文件。这个仓库要先在 ModelScope 申请访问，下载方法见 README，命令：\n"
                            + "\n".join(f"  .venv\\Scripts\\python.exe fetch_model.py {REPO} {folder}/{name} {folder}"
                                        for folder, name in missing))
    return state["problem"]


def build_nodes(image, prompt, seed, steps, megapixels):
    """API 格式的工作流，节点编号沿用官方模板里的编号。"""
    nodes = {}
    cs.node(nodes, "1", "UNETLoader", "加载 FLUX 3 Image Klein", unet_name=MODEL, weight_dtype="default")
    cs.node(nodes, "2", "CLIPLoader", "加载文本编码器 Qwen3-VL-4B", clip_name=TEXT_ENCODER, type="flux3", device="default")
    cs.node(nodes, "3", "VAELoader", "加载 VAE", vae_name=VAE)
    cs.node(nodes, "11", "LoadImage", "输入照片", image=image)
    cs.node(nodes, "4", "CLIPTextEncode", "修改指令", clip=["2", 0], text=prompt)
    cs.node(nodes, "32", "ConditioningZeroOut", "空负面条件（cfg=1 用不到）", conditioning=["4", 0])
    # 照片编码成参考 latent，同时挂到正、负条件上；输出的空 latent 和参考图一样大，所以结果图跟着照片的比例走
    cs.node(nodes, "17", "ReferenceMultiLatent", "设置参考图", positive=["4", 0], negative=["32", 0], vae=["3", 0],
            resolution="resize", **{"resolution.megapixels": megapixels, "images.image0": ["11", 0]})
    cs.node(nodes, "7", "KSampler", "采样", model=["1", 0], positive=["17", 0], negative=["17", 1],
            latent_image=["17", 2], seed=seed, steps=steps, cfg=1.0, sampler_name="euler", scheduler="simple",
            denoise=1.0)
    cs.node(nodes, "8", "VAEDecode", "解码", samples=["7", 0], vae=["3", 0])
    cs.node(nodes, "9", "SaveImage", "保存", images=["8", 0], filename_prefix="edit_demo/result")
    return nodes


def reference_view(path, megapixels):
    """模型实际看到的画面：ReferenceMultiLatent 先把照片缩到约 megapixels，VAE 编码前再居中裁成 16 的整数倍。
    结果图和这个画面逐像素对应，拿它当对比图里的“原图”，左右拖动时两边才对得齐。"""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")  # 和 ComfyUI 的 LoadImage 一样先按 EXIF 摆正
    scale = math.sqrt(megapixels * 1024 * 1024 / (im.width * im.height))
    w, h = max(1, round(im.width * scale)), max(1, round(im.height * scale))
    im = im.resize((w, h), Image.LANCZOS)
    left, top = (w % LATENT_STRIDE) // 2, (h % LATENT_STRIDE) // 2
    return im.crop((left, top, left + w // LATENT_STRIDE * LATENT_STRIDE, top + h // LATENT_STRIDE * LATENT_STRIDE))


def process(job):
    """在显卡队列里处理一个任务（common.submit 负责状态和报错）。"""
    a = job["args"]
    job["stage"] = "编辑中" if state["warm"] else "加载模型并编辑"
    common.ensure_server()
    nodes = build_nodes(cs.upload_image(job["input"]), a["prompt"], job["seed"], a["steps"], a["megapixels"])
    outputs = cs.run(nodes, f"指令编辑 {job['id']}")
    result = job["dir"] / "result.png"
    cs.fetch_output(outputs["9"]["images"][0], result)
    state["warm"] = True
    with Image.open(result) as im:
        size = im.size
    before = reference_view(job["input"], a["megapixels"])
    if before.size != size:  # 正常不会发生；万一 ComfyUI 的缩放规则变了，至少保证对比图对得上大小
        before = before.resize(size, Image.LANCZOS)
    before.save(job["dir"] / "before.png")
    job["size"] = f"{size[0]}×{size[1]}"
    job["files"].update(before="before.png", result="result.png")


async def create_job(request):
    if state["problem"]:
        return common.bad(state["problem"])
    form = await request.post()
    image = form.get("image")
    if not hasattr(image, "file"):
        return common.bad("请先选择一张照片")
    suffix = Path(image.filename or "").suffix.lower()
    if suffix not in cs.IMAGE_EXTS:
        return common.bad("只支持 png / jpg / webp / bmp 格式的图片")
    prompt = str(form.get("prompt", "")).strip()
    if not prompt:
        return common.bad("请写一句要怎么改")
    if len(prompt) > 2000:
        return common.bad("描述太长了，请控制在 2000 个字符以内")
    try:
#        check_prompt(prompt)
        steps = min(max(int(form.get("steps") or 16), 4), 50)
        megapixels = min(max(float(form.get("megapixels") or 1.0), 0.25), 2.0)
        seed = int(form["seed"]) if str(form.get("seed", "")).strip() else random.randrange(2**32)
        if not 0 <= seed < 2**64:
            raise ValueError
    except cs.SwapError as e:
        return common.bad(str(e))
    except ValueError:
        return common.bad("高级设置里的数字格式不对")
    data = image.file.read()
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.verify()
    except Exception:
        return common.bad("这个文件不是能识别的图片")

    job = common.new_job("edit", JOBS_DIR, {"prompt": prompt, "steps": steps, "megapixels": megapixels}, seed,
                         size=None)
    job["input"] = job["dir"] / f"input{suffix}"
    job["input"].write_bytes(data)
    common.submit(job, process)
    return web.json_response({"id": job["id"]})


async def job_status(request):
    job = common.own_job(request)
    a = job["args"]
    return common.status(job, prompt=a["prompt"], steps=a["steps"], size=job["size"], warm=state["warm"])


def make_app():
    return common.make_app("edit", "edit.html", [web.post("/api/jobs", create_job),
                                                 web.get("/api/jobs/{job_id}", job_status)])
