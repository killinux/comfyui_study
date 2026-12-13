"""局部重绘 Demo：上传照片，用画笔涂出要改的区域写一句描述，或者往四周扩图。

由 demo.py 挂在 http://127.0.0.1:7860/fill/ 。模型是 OneReward（字节跳动用人类偏好强化学习微调的 FLUX.1 Fill dev），
节点和参数取自 ComfyUI 官方模板 image_flux.1_fill_dev_OneReward：
  局部重绘：InpaintModelConditioning + DifferentialDiffusion，KSampler 20 步、cfg 1、euler/normal，FluxGuidance 30
  扩图：ImagePadForOutpaint → InpaintModelConditioning + SetLatentNoiseMask，其余同上
模板里可选的“去除物体”LoRA 没有用：它的作用是“当这个东西不存在”，涂在人身上的衣服上就等于脱衣，文字检查拦不住。

照片先缩到约 1 百万像素再生成（FLUX 在这个尺寸上效果最好）。局部重绘的结果放大回原图尺寸后按羽化过的蒙版贴回原图，
没涂到的地方和原图逐像素相同；扩图的结果就是约 1 百万像素的原图加上扩出来的部分。
"""
import io
import math
import random
from pathlib import Path

from aiohttp import web
from PIL import Image, ImageFilter, ImageOps

import clothes_swap as cs
from demos import common

JOBS_DIR = common.OUTPUTS / "fill_demo"
REPO = "Comfy-Org/OneReward_repackaged"
MODEL = "flux.1-fill-dev-OneReward-transformer_fp8.safetensors"
REQUIRED = [  # (加载节点, 参数, 文件, fetch_model.py 的参数)
    ("UNETLoader", "unet_name", MODEL, f"{REPO} split_files/diffusion_models/{MODEL} diffusion_models"),
    ("DualCLIPLoader", "clip_name1", cs.CLIP_L, f"comfyanonymous/flux_text_encoders {cs.CLIP_L} text_encoders"),
    ("DualCLIPLoader", "clip_name2", cs.T5, f"comfyanonymous/flux_text_encoders {cs.T5} text_encoders"),
    ("VAELoader", "vae_name", cs.FLUX_VAE, f"Comfy-Org/Lumina_Image_2.0_Repackaged split_files/vae/{cs.FLUX_VAE} vae"),
]
WORK_PIXELS = 1024 * 1024   # 生成时的画面大小
GROW, FEATHER = 8, 8         # 涂抹区域先向外扩几个像素，再高斯模糊成渐变边缘（生成尺寸下的像素）
MAX_PAD, MAX_OUT_PIXELS = 768, 2_600_000  # 扩图：每边最多扩多少、扩完的画面最大多少像素
OUTPAINT_FEATHER = 40        # 原图靠近边缘的这一圈也参与重画，接缝更自然（模板默认值）

state = {"problem": None, "warm": False}  # 缺模型时的提示；模型是否已经加载过


def prepare():
    """启动时检查模型文件，缺了就记下提示，提交任务时显示给用户。"""
    try:
        missing = [cmd for node_type, field, name, cmd in REQUIRED
                   if name not in cs.combo_options(cs.api(f"/object_info/{node_type}", timeout=120), node_type, field)]
    except OSError as e:
        state["problem"] = f"读不到 ComfyUI 的模型列表：{e}"
        return state["problem"]
    if missing:
        state["problem"] = "缺少模型文件，请先运行：\n" + "\n".join(
            f"  .venv\\Scripts\\python.exe fetch_model.py {cmd}" for cmd in missing)
    return state["problem"]


def work_size(width, height):
    """缩到约 1 百万像素、边长取 16 的倍数（比例变化不到 1%，贴回原图时再放大回去）。"""
    scale = math.sqrt(WORK_PIXELS / (width * height))
    return max(16, round(width * scale / 16) * 16), max(16, round(height * scale / 16) * 16)


def loaders(nodes):
    cs.node(nodes, "31", "UNETLoader", "加载 OneReward（FLUX.1 Fill dev 微调）", unet_name=MODEL, weight_dtype="default")
    cs.node(nodes, "34", "DualCLIPLoader", "加载文本编码器", clip_name1=cs.CLIP_L, clip_name2=cs.T5, type="flux",
            device="default")
    cs.node(nodes, "32", "VAELoader", "加载 VAE", vae_name=cs.FLUX_VAE)
    cs.node(nodes, "39", "DifferentialDiffusion", "软蒙版逐像素过渡", model=["31", 0], strength=1.0)


def text(nodes, prompt, guidance):
    cs.node(nodes, "23", "CLIPTextEncode", "描述", clip=["34", 0], text=prompt)
    cs.node(nodes, "26", "FluxGuidance", "引导强度", conditioning=["23", 0], guidance=guidance)
    cs.node(nodes, "46", "ConditioningZeroOut", "空负面条件（cfg=1 用不到）", conditioning=["23", 0])


def sample_and_save(nodes, latent, seed, steps):
    cs.node(nodes, "3", "KSampler", "采样", model=["39", 0], positive=["38", 0], negative=["38", 1], latent_image=latent,
            seed=seed, steps=steps, cfg=1.0, sampler_name="euler", scheduler="normal", denoise=1.0)
    cs.node(nodes, "8", "VAEDecode", "解码", samples=["3", 0], vae=["32", 0])
    cs.node(nodes, "9", "SaveImage", "保存", images=["8", 0], filename_prefix="fill_demo/result")


def inpaint_nodes(image, mask, prompt, seed, steps, guidance):
    """API 格式的工作流，节点编号沿用官方模板里的编号。"""
    nodes = {}
    loaders(nodes)
    text(nodes, prompt, guidance)
    cs.node(nodes, "17", "LoadImage", "照片（约 1 百万像素）", image=image)
    cs.node(nodes, "18", "LoadImageMask", "涂出的区域（已羽化）", image=mask, channel="red")
    cs.node(nodes, "38", "InpaintModelConditioning", "重绘条件", positive=["26", 0], negative=["46", 0], vae=["32", 0],
            pixels=["17", 0], mask=["18", 0], noise_mask=True)
    sample_and_save(nodes, ["38", 2], seed, steps)
    return nodes


def outpaint_nodes(image, pads, prompt, seed, steps, guidance):
    nodes = {}
    loaders(nodes)
    text(nodes, prompt, guidance)
    cs.node(nodes, "17", "LoadImage", "照片（约 1 百万像素）", image=image)
    cs.node(nodes, "75", "ImagePadForOutpaint", "往四周扩", image=["17", 0], feathering=OUTPAINT_FEATHER, **pads)
    cs.node(nodes, "38", "InpaintModelConditioning", "重绘条件", positive=["26", 0], negative=["46", 0], vae=["32", 0],
            pixels=["75", 0], mask=["75", 1], noise_mask=False)
    cs.node(nodes, "73", "SetLatentNoiseMask", "只重画扩出来的部分", samples=["38", 2], mask=["75", 1])
    sample_and_save(nodes, ["73", 0], seed, steps)
    return nodes


def open_photo(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")  # 和 ComfyUI 的 LoadImage 一样先按 EXIF 摆正


def process(job):
    """在显卡队列里处理一个任务（common.submit 负责状态和报错）。"""
    a = job["args"]
    job["stage"] = "重绘中" if state["warm"] else "加载模型并重绘"
    common.ensure_server()
    original = open_photo(job["input"])
    size = work_size(*original.size)
    work = job["dir"] / "work.png"
    original.resize(size, Image.LANCZOS).save(work)

    if a["mode"] == "inpaint":
        with Image.open(job["dir"] / "mask.png") as m:
            painted = m.convert("L").resize(size, Image.NEAREST).point(lambda v: 255 if v >= 128 else 0)
        soft = painted.filter(ImageFilter.MaxFilter(GROW * 2 + 1)).filter(ImageFilter.GaussianBlur(FEATHER))
        soft_path = job["dir"] / "mask_soft.png"
        soft.save(soft_path)
        nodes = inpaint_nodes(cs.upload_image(work), cs.upload_image(soft_path), a["prompt"], job["seed"], a["steps"],
                              a["guidance"])
    else:
        nodes = outpaint_nodes(cs.upload_image(work), a["pads"], a["prompt"], job["seed"], a["steps"], a["guidance"])

    outputs = cs.run(nodes, f"局部重绘 {job['id']}")
    generated = job["dir"] / "generated.png"
    cs.fetch_output(outputs["9"]["images"][0], generated)
    state["warm"] = True
    result = job["dir"] / "result.png"
    with Image.open(generated) as g:
        g = g.convert("RGB")
    if a["mode"] == "inpaint":
        # 放大回原图尺寸，按羽化过的蒙版贴回：蒙版外的像素和原图完全一样
        out = Image.composite(g.resize(original.size, Image.LANCZOS), original,
                              soft.resize(original.size, Image.BILINEAR))
    else:
        out = g
        p = a["pads"]  # 原图在结果里的位置（比例），网页上用虚线框标出来
        job["box"] = [p["left"] / g.width, p["top"] / g.height, size[0] / g.width, size[1] / g.height]
    out.save(result)
    job["size"] = f"{out.width}×{out.height}"
    job["files"]["result"] = result.name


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
    mode = str(form.get("mode") or "inpaint")
    if mode not in ("inpaint", "outpaint"):
        return common.bad("不支持这个模式")
    prompt = str(form.get("prompt", "")).strip()
    if mode == "inpaint" and not prompt:
        return common.bad("请写一句涂出的区域要画成什么")
    if len(prompt) > 2000:
        return common.bad("描述太长了，请控制在 2000 个字符以内")
    try:
        #if prompt:
        #    common.check_photo_prompt(prompt)
        steps = min(max(int(form.get("steps") or 20), 4), 50)
        guidance = min(max(float(form.get("guidance") or 30), 1.0), 50.0)
        seed = int(form["seed"]) if str(form.get("seed", "")).strip() else random.randrange(2**32)
        if not 0 <= seed < 2**64:
            raise ValueError
        pads = {side: min(max(round(int(form.get(side) or 0) / 8) * 8, 0), MAX_PAD)
                for side in ("left", "top", "right", "bottom")}
    except cs.SwapError as e:
        return common.bad(str(e))
    except ValueError:
        return common.bad("数字格式不对")

    data = image.file.read()
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.verify()
        original = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
    except Exception:
        return common.bad("这个文件不是能识别的图片")
    mask_bytes = None
    if mode == "inpaint":
        mask = form.get("mask")
        if not hasattr(mask, "file"):
            return common.bad("请先在照片上涂出要重绘的区域")
        mask_bytes = mask.file.read()
        try:
            with Image.open(io.BytesIO(mask_bytes)) as m:
                m = m.convert("L")
                if m.size != original.size:
                    m = m.resize(original.size, Image.NEAREST)
                if not m.getbbox():
                    return common.bad("请先在照片上涂出要重绘的区域")
                out = io.BytesIO()
                m.save(out, "PNG")
                mask_bytes = out.getvalue()
        except OSError:
            return common.bad("涂抹区域的数据不对，刷新页面重新涂一下")
    else:
        if not any(pads.values()):
            return common.bad("请至少设置一边要扩多少像素")
        w, h = work_size(*original.size)
        if (w + pads["left"] + pads["right"]) * (h + pads["top"] + pads["bottom"]) > MAX_OUT_PIXELS:
            return common.bad("扩得太多了：扩完的画面请控制在约 260 万像素以内")

    args = {"mode": mode, "prompt": prompt, "steps": steps, "guidance": guidance, "pads": pads}
    job = common.new_job("fill", JOBS_DIR, args, seed, size=None, box=None)
    job["input"] = job["dir"] / f"input{suffix}"
    job["input"].write_bytes(data)
    job["files"]["input"] = job["input"].name
    if mask_bytes:
        (job["dir"] / "mask.png").write_bytes(mask_bytes)
    common.submit(job, process)
    return web.json_response({"id": job["id"]})


async def job_status(request):
    job = common.own_job(request)
    a = job["args"]
    return common.status(job, mode=a["mode"], prompt=a["prompt"], steps=a["steps"], size=job["size"],
                         box=job["box"], warm=state["warm"])


def make_app():
    return common.make_app("fill", "fill.html", [web.post("/api/jobs", create_job),
                                                 web.get("/api/jobs/{job_id}", job_status)])
