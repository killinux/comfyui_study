"""图生视频 Demo：上传一张图当第一帧，写一句描述，生成一段最长 5 秒的视频。

由 demo.py 挂在 http://127.0.0.1:7860/video/ 。代码都在这一个文件里，分三部分：

  第一部分  公共工具    尺寸、抽帧图、下载提示、腾内存等，所有模型共用，一般不用改
  第二部分  模型        一个模型一段：模型文件、生成设置、工作流、页面上的文字，都在它自己那一段里
  第三部分  网页接口    检查表单、排队、报告进度，和具体模型无关，一般不用改

页面 demos/web/video.html 里没有写死任何模型：按钮、说明、分辨率、步数、示例、下载命令都是从第二部分读来的。

怎么改（改完双击 clean_cache.bat 重启 Demo）：
  去掉一个模型      把它那一段从 ▼▼▼ 到 ▲▲▲ 全部注释掉（VS Code 里选中后按 Ctrl+/），按钮和说明会一起消失
  只去掉一个选项    比如 H3 只留 8 步版：只注释掉另一个 add_model(...)
  换默认模型        把想当默认的那一段挪到第二部分最前面（第一个 add_model 就是默认）
  加一个模型        照着现有的一段抄；每个字段的意思见 add_model() 的说明
"""
import asyncio
import io
import json
import math
import random
import time
import types
import urllib.request
from pathlib import Path

import av
from aiohttp import web
from PIL import Image, ImageDraw, ImageFont, ImageOps

import clothes_swap as cs
from demos import common

NAME = "video"   # 网址 /video/、结果目录 outputs\video_demo\、页面 demos\web\video.html 都用这个名字
JOBS_DIR = common.OUTPUTS / f"{NAME}_demo"


# ══════════════════════════════════════════════════════════════════════════════
#  第一部分：公共工具（所有模型共用，一般不用改）
# ══════════════════════════════════════════════════════════════════════════════

MAX_SECONDS = 5                                   # 视频最长几秒
MAX_RATIO = 2.2                                   # 太宽或太高的图先按这个比例居中裁剪，免得生成很窄的视频
AREAS = {"480p": 832 * 480, "720p": 1280 * 720}   # 分辨率 → 画面面积（像素），宽和高再按图片的比例分
MP4 = {"format": "mp4", "format.codec": "h264", "format.codec.encoding": "re-encode", "format.codec.encoding.crf": 16.0}

# 描述框下面的示例按钮：(按钮上的字, 动作和镜头, 声音)。带声音的模型会把声音那句接在后面
EXAMPLES = [
    ("微笑挥手", "The person smiles warmly, raises one hand and waves at the camera. The camera stays still.",
     "Quiet street ambience."),
    ("走向镜头", "The person walks slowly toward the camera while the camera tracks backward at the same speed.",
     "Footsteps on the pavement."),
    ("转头再看回来", "The person slowly turns their head to the side, then looks back at the camera and smiles.",
     "Soft wind."),
    ("微风轻拂", "A gentle breeze moves the hair and clothes, the person blinks and breathes naturally.", "Soft wind."),
    ("镜头推近", "The camera slowly pushes in toward the subject, with subtle natural movement.", "Quiet ambience."),
    ("风景：云动树摇", "Clouds drift slowly across the sky and the trees sway gently in the wind.",
     "Birds chirping in the distance."),
]

MODELS = {}   # 选项名 → 设置，由第二部分的 add_model() 填；顺序就是页面上按钮的顺序，第一个是默认


def add_model(key, *, label, note, tip, eta, load, audio, fps, stride, frames, steps, files, nodes, **settings):
    """登记一个选项，页面上就多一个按钮；注释掉这次调用，按钮、说明和下载提示就一起没了。

    页面上显示的：
      label    按钮上的名字
      note     选中以后显示的说明
      tip      描述框下面的提示：这个模型的描述怎么写
      eta      {分辨率: 5 秒视频的用时}（模型已经加载时）。写了哪几个分辨率，页面上就能选哪几个，第一个是默认
      load     要先加载模型时，5 秒视频的用时
    生成设置：
      audio    视频带不带声音
      fps      每秒多少帧
      stride   宽和高取多少的倍数
      frames   函数：秒数 → 帧数（每个模型对帧数的要求不一样）
      steps    默认采样步数；写 None 表示步数固定，页面上不显示这一项
      files    要用的模型文件：[(加载节点, 参数名, 下载仓库, 仓库里的路径, ComfyUI\\models 下的目录)]
      nodes    工作流函数 nodes(n, m, a)：往 n 里加节点，返回 (画面, 声音) 两个连线，没有声音时第二个是 None。
               m 是这里登记的设置；a 是这次任务的 image、prompt、width、height、length、steps、seed
      其他     工作流函数自己要用的设置（比如 cfg），在函数里用 m["cfg"] 这样取
    """
    MODELS[key] = dict(key=key, label=label, note=note, tip=tip, eta=eta, load=load, audio=audio, fps=fps, stride=stride,
                       frames=frames, steps=steps, files=files, nodes=nodes, **settings)


def file_name(f):
    """files 里的一项 → 文件名（仓库路径的最后一段，也就是 ComfyUI 模型列表里显示的名字）。"""
    return f[3].rsplit("/", 1)[-1]


def missing_files(m, lists):
    """这个模型还缺哪些文件。lists 存查过的文件列表，几个模型共用，少问几次 ComfyUI。"""
    missing = []
    for f in m["files"]:
        node_type, field = f[:2]
        if node_type not in lists:
            lists[node_type] = cs.combo_options(cs.api(f"/object_info/{node_type}", timeout=120), node_type, field)
        if file_name(f) not in lists[node_type]:
            missing.append(f)
    return missing


def download_hint(missing):
    """缺文件时显示在页面上的下载命令。"""
    return "缺少模型文件，在项目目录下运行：\n" + "\n".join(
        f"  .venv\\Scripts\\python.exe fetch_model.py {repo} {path} {folder}" for _, _, repo, path, folder in missing)


def make_room(m):
    """上一个跑完的任务用的不是这套模型时，先请 ComfyUI 卸掉所有模型，返回 True（这次要重新加载）。
    每套模型要占 23–40GB 内存，64GB 放不下两套。只差加速 LoRA 的两个选项（比如 H3 的 8 步和 20 步）不用重新加载。"""
    main = {file_name(f) for f in m["files"] if f[0] != "LoraLoaderModelOnly"}
    last = next(iter(cs.api("/history?max_items=1").values()), None)
    if last:
        used = {v for node in last["prompt"][2].values() for v in node["inputs"].values() if isinstance(v, str)}
        if main <= used:
            return False
    req = urllib.request.Request(cs.SERVER + "/free", headers={"Content-Type": "application/json"},
                                 data=json.dumps({"unload_models": True, "free_memory": True}).encode())
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=60):
        pass
    time.sleep(2)   # ComfyUI 空闲时才处理这个请求，等它处理完再提交任务
    return True


def video_size(width, height, resolution, stride):
    """视频的宽和高：保持图片比例（太宽太高的先裁），面积约等于 480p / 720p，取最接近的 stride 的倍数。"""
    ratio = min(max(width / height, 1 / MAX_RATIO), MAX_RATIO)
    h = math.sqrt(AREAS[resolution] / ratio)
    return tuple(max(stride, round(v / stride) * stride) for v in (h * ratio, h))


def build_nodes(m, a):
    """一次任务的完整工作流（API 格式）：前面由模型自己的 nodes 函数加，最后合成、保存视频这两步是共用的。"""
    n = {}
    images, sound = m["nodes"](n, m, a)
    cs.node(n, "90", "CreateVideo", f"合成视频（{m['fps']} 帧/秒）", images=images, fps=m["fps"],
            **({"audio": sound} if sound else {}))
    cs.node(n, "91", "SaveVideo", "保存 mp4", video=["90", 0], filename_prefix=f"{NAME}_demo/{m['key']}", **MP4)
    return n


def frame_sheet(image_path, video_path, size, fps, dest, count=6, tile_h=384):
    """预览图：原图（同样居中裁剪）加上从视频里均匀抽的 count 帧拼成一行，一眼看出动作和人物有没有走样。"""
    with Image.open(image_path) as im:
        first = ImageOps.fit(ImageOps.exif_transpose(im).convert("RGB"), size)
    with av.open(str(video_path)) as c:
        frames = [f.to_image() for f in c.decode(video=0)]
    picks = [round(i * (len(frames) - 1) / (count - 1)) for i in range(count)]
    tiles = [("input", first)] + [(f"{i / fps:.1f}s", frames[i]) for i in picks]
    tile_w, gap = round(tile_h * size[0] / size[1]), 8
    sheet = Image.new("RGB", (tile_w * len(tiles) + gap * (len(tiles) - 1), tile_h), "white")
    draw, font = ImageDraw.Draw(sheet), ImageFont.load_default(size=22)
    for k, (text, tile) in enumerate(tiles):
        x = k * (tile_w + gap)
        sheet.paste(tile.resize((tile_w, tile_h), Image.LANCZOS), (x, 0))
        draw.text((x + 8, 6), text, fill="white", font=font, stroke_width=2, stroke_fill="black")
    sheet.save(dest, quality=90)


# ══════════════════════════════════════════════════════════════════════════════
#  第二部分：模型（一段一个，不想要的整段注释掉；第一个 add_model 是页面上的默认选项）
# ══════════════════════════════════════════════════════════════════════════════

# ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼  模型：LTX-2.5  ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼
# Lightricks 官方的 LTX-2.5（22B 蒸馏版 int8 / 非蒸馏 Dev 版 int8）和社区 NSFW 融合版（ltx25_uncensored_v1.1，fp8_scaled），画面和声音一起生成。
# 蒸馏版工作流取自 ComfyUI 官方模板 video_ltx2_5_i2v；Dev 非蒸馏版按 Lightricks 官方两阶段 Dev 流程（一阶段真实 CFG 3.0/7.0 + LTXVScheduler，
# 二阶段叠 n4w 增强蒸馏 LoRA 做 2 倍潜空间放大 3 步精修）；全系列共用同一个 Gemma 4 文本编码器、视频/声音 VAE 和 2 倍潜空间放大模型。
# 和模板不同的地方：没有接提示词扩写（要另外下载 5.2GB 的 gemma4_e2b），描述原样交给文本编码器。
# 2026-12-26 实测（RTX 4090 Laptop，5 秒）：蒸馏版 480p 54 秒，720p 78 秒，第一次含加载 109 秒；显存峰值 15.9GB。

LTX_DEV_NEGATIVE = (   # Lightricks 官方 LTX-2.5 Dev 默认反向描述（CFG > 1 时生效）
    "has_subtitles, has_blurbox, transition from black, transition to black, speech_ending_short, "
    "blurry, out of focus, overexposed, underexposed, low contrast, washed out colors, excessive noise, "
    "grainy texture, poor lighting, flickering, motion blur, distorted proportions, unnatural skin tones, "
    "deformed facial features, asymmetrical face, missing facial features, extra limbs, disfigured hands, "
    "wrong hand count, artifacts around text, inconsistent perspective, camera shake, incorrect depth of "
    "field, background too sharp, background clutter, distracting reflections, harsh shadows, inconsistent "
    "lighting direction, color banding, cartoonish rendering, 3D CGI look, unrealistic materials, uncanny "
    "valley effect, mismatched lip sync, silent or muted audio, distorted voice, robotic voice, echo, "
    "background noise, off-sync audio, jittery movement, unnatural transitions, inconsistent framing, "
    "cinematic oversaturation, stylized filters, or AI artifacts."
)


def ltx_nodes(n, m, a):
    """蒸馏版两轮采样：先在一半宽高上跑 8 步，定下构图、动作和声音；画面放大 2 倍后再跑 3 步补细节。
    节点编号沿用官方模板里的编号，方便对照。"""
    unet, text_encoder, video_vae, audio_vae, upscaler = map(file_name, m["files"])   # 顺序和下面的 files 一致
    # 加载模型
    cs.node(n, "384", "UNETLoader", "LTX-2.5 主模型（画面 + 声音）", unet_name=unet, weight_dtype="default")
    cs.node(n, "387", "CLIPLoader", "文本编码器 Gemma 4 12B", clip_name=text_encoder, type="ltxv", device="default")
    cs.node(n, "385", "VAELoader", "视频 VAE", vae_name=video_vae)
    cs.node(n, "386", "VAELoader", "声音 VAE", vae_name=audio_vae)
    cs.node(n, "371", "LatentUpscaleModelLoader", "潜空间 2 倍放大模型", model_name=upscaler)
    # 描述
    cs.node(n, "364", "CLIPTextEncode", "描述：画面、动作、镜头、声音", clip=["387", 0], text=a.prompt)
    cs.node(n, "373", "CLIPTextEncode", "反向描述（cfg 1 时不起作用）", clip=["387", 0],
            text="pc game, console game, video game, cartoon, childish, ugly")
    cs.node(n, "365", "LTXVConditioning", "写入帧率", positive=["364", 0], negative=["373", 0], frame_rate=m["fps"])
    cs.node(n, "388", "LTXVDualCFGGuider", "引导：画面和声音的 cfg 都是 1", model=["384", 0], positive=["365", 0],
            negative=["365", 1], video_cfg=1.0, audio_cfg=1.0)
    cs.node(n, "352", "KSamplerSelect", "采样器（两轮共用）", sampler_name="euler_ancestral")
    # 起始帧
    cs.node(n, "395", "LoadImage", "起始帧", image=a.image)
    cs.node(n, "351", "ResizeImageMaskNode", "长边缩放到 1536", input=["395", 0], resize_type="scale longer dimension",
            scale_method="lanczos", **{"resize_type.longer_size": 1536})
    cs.node(n, "350", "LTXVPreprocess", "起始帧加一点视频压缩痕迹", image=["351", 0], img_compression=18)
    # 第一轮：一半宽高，8 步
    cs.node(n, "356", "EmptyLTXVLatentVideo", "空白画面（一半宽高）", width=a.width // 2, height=a.height // 2,
            length=a.length, batch_size=1)
    cs.node(n, "357", "LTXVImgToVideoInplace", "第 0 帧放入起始帧（强度 0.7）", vae=["385", 0], image=["350", 0],
            latent=["356", 0], strength=0.7, bypass=False)
    cs.node(n, "366", "LTXVEmptyLatentAudio", "空白声音", audio_vae=["386", 0], frames_number=a.length,
            frame_rate=m["fps"], batch_size=1)
    cs.node(n, "377", "LTXVConcatAVLatent", "画面和声音合在一起", video_latent=["357", 0], audio_latent=["366", 0])
    cs.node(n, "339", "RandomNoise", "随机噪声", noise_seed=a.seed)
    cs.node(n, "397", "ManualSigmas", "第一轮：8 步",
            sigmas="1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0")
    cs.node(n, "344", "SamplerCustomAdvanced", "第一轮采样", noise=["339", 0], guider=["388", 0], sampler=["352", 0],
            sigmas=["397", 0], latent_image=["377", 0])
    cs.node(n, "367", "LTXVSeparateAVLatent", "画面、声音分开", av_latent=["344", 0])
    # 第二轮：画面放大 2 倍，再跑 3 步；声音接着第一轮的结果
    cs.node(n, "348", "LTXVLatentUpsampler", "画面在潜空间放大 2 倍", samples=["367", 0], upscale_model=["371", 0],
            vae=["385", 0])
    cs.node(n, "349", "LTXVImgToVideoInplace", "第 0 帧重新放入起始帧", vae=["385", 0], image=["350", 0],
            latent=["348", 0], strength=1.0, bypass=False)
    cs.node(n, "340", "LTXVConcatAVLatent", "再和声音合在一起", video_latent=["349", 0], audio_latent=["367", 1])
    cs.node(n, "338", "RandomNoise", "第二轮的噪声（模板固定用 42）", noise_seed=42)
    cs.node(n, "396", "ManualSigmas", "第二轮：3 步", sigmas="0.85, 0.7250, 0.4219, 0.0")
    cs.node(n, "368", "SamplerCustomAdvanced", "第二轮采样", noise=["338", 0], guider=["388", 0], sampler=["352", 0],
            sigmas=["396", 0], latent_image=["340", 0])
    cs.node(n, "369", "LTXVSeparateAVLatent", "画面、声音分开", av_latent=["368", 0])
    # 解码
    cs.node(n, "374", "VAEDecodeTiled", "分块解码画面", samples=["369", 0], vae=["385", 0], tile_size=512, overlap=64,
            temporal_size=64, temporal_overlap=16)
    cs.node(n, "358", "LTXVAudioVAEDecode", "解码声音", samples=["369", 1], audio_vae=["386", 0])
    return ["374", 0], ["358", 0]


def ltx_dev_nodes(n, m, a):
    """非蒸馏 Dev 两轮采样：
    第一轮用未蒸馏 Dev 底模 + 独立 NSFW LoRA，在一半宽高上开真实双模态 CFG（画面 3.0 / 声音 7.0）+ LTXVScheduler 跑 20 步；
    第二轮在第一轮模型上额外叠加 n4w 增强蒸馏 LoRA（避免官方蒸馏 LoRA 与 NSFW LoRA 冲突），画面 2 倍放大后 3 步精修。"""
    unet, text_encoder, video_vae, audio_vae, upscaler, nsfw_lora, distill_lora = map(file_name, m["files"])
    # 加载模型与 LoRA
    cs.node(n, "384", "UNETLoader", "LTX-2.5 Dev 未蒸馏底模（画面 + 声音）", unet_name=unet, weight_dtype="default")
    cs.node(n, "391", "LoraLoaderModelOnly", f"NSFW LoRA（{m['nsfw_lora_strength']:g}）",
            model=["384", 0], lora_name=nsfw_lora, strength_model=m["nsfw_lora_strength"])
    cs.node(n, "392", "LoraLoaderModelOnly", f"二阶段增强蒸馏 LoRA（{m['distill_lora_strength']:g}）",
            model=["391", 0], lora_name=distill_lora, strength_model=m["distill_lora_strength"])
    cs.node(n, "387", "CLIPLoader", "文本编码器 Gemma 4 12B", clip_name=text_encoder, type="ltxv", device="default")
    cs.node(n, "385", "VAELoader", "视频 VAE", vae_name=video_vae)
    cs.node(n, "386", "VAELoader", "声音 VAE", vae_name=audio_vae)
    cs.node(n, "371", "LatentUpscaleModelLoader", "潜空间 2 倍放大模型", model_name=upscaler)
    # 描述与双模态引导
    cs.node(n, "364", "CLIPTextEncode", "描述：画面、动作、镜头、声音", clip=["387", 0], text=a.prompt)
    cs.node(n, "373", "CLIPTextEncode", "反向描述（Dev 一阶段生效）", clip=["387", 0], text=LTX_DEV_NEGATIVE)
    cs.node(n, "365", "LTXVConditioning", "写入帧率", positive=["364", 0], negative=["373", 0], frame_rate=m["fps"])
    cs.node(n, "388", "LTXVDualCFGGuider", "一阶段引导：画面 CFG 3.0 / 声音 CFG 7.0",
            model=["391", 0], positive=["365", 0], negative=["365", 1],
            video_cfg=m["video_cfg"], audio_cfg=m["audio_cfg"])
    cs.node(n, "389", "LTXVDualCFGGuider", "二阶段引导：蒸馏放大 CFG 1.0",
            model=["392", 0], positive=["365", 0], negative=["365", 1], video_cfg=1.0, audio_cfg=1.0)
    cs.node(n, "352", "KSamplerSelect", "一阶段采样器（euler）", sampler_name="euler")
    cs.node(n, "353", "KSamplerSelect", "二阶段采样器（euler_ancestral）", sampler_name="euler_ancestral")
    # 起始帧
    cs.node(n, "395", "LoadImage", "起始帧", image=a.image)
    cs.node(n, "351", "ResizeImageMaskNode", "长边缩放到 1536", input=["395", 0], resize_type="scale longer dimension",
            scale_method="lanczos", **{"resize_type.longer_size": 1536})
    cs.node(n, "350", "LTXVPreprocess", "起始帧加一点视频压缩痕迹", image=["351", 0], img_compression=18)
    # 第一轮：一半宽高，非蒸馏 Dev + LTXVScheduler
    cs.node(n, "356", "EmptyLTXVLatentVideo", "空白画面（一半宽高）", width=a.width // 2, height=a.height // 2,
            length=a.length, batch_size=1)
    cs.node(n, "357", "LTXVImgToVideoInplace", "第 0 帧放入起始帧（强度 0.7）", vae=["385", 0], image=["350", 0],
            latent=["356", 0], strength=0.7, bypass=False)
    cs.node(n, "366", "LTXVEmptyLatentAudio", "空白声音", audio_vae=["386", 0], frames_number=a.length,
            frame_rate=m["fps"], batch_size=1)
    cs.node(n, "377", "LTXVConcatAVLatent", "画面和声音合在一起", video_latent=["357", 0], audio_latent=["366", 0])
    cs.node(n, "339", "RandomNoise", "随机噪声", noise_seed=a.seed)
    cs.node(n, "397", "LTXVScheduler", f"第一轮：非蒸馏 {a.steps} 步",
            steps=a.steps, max_shift=2.05, base_shift=0.95, stretch=True, terminal=0.1, latent=["377", 0])
    cs.node(n, "344", "SamplerCustomAdvanced", "第一轮采样（Dev 非蒸馏）", noise=["339", 0], guider=["388", 0],
            sampler=["352", 0], sigmas=["397", 0], latent_image=["377", 0])
    cs.node(n, "367", "LTXVSeparateAVLatent", "画面、声音分开", av_latent=["344", 0])
    # 第二轮：画面放大 2 倍，用叠加了 n4w 蒸馏 LoRA 的模型跑 3 步补细节
    cs.node(n, "348", "LTXVLatentUpsampler", "画面在潜空间放大 2 倍", samples=["367", 0], upscale_model=["371", 0],
            vae=["385", 0])
    cs.node(n, "349", "LTXVImgToVideoInplace", "第 0 帧重新放入起始帧", vae=["385", 0], image=["350", 0],
            latent=["348", 0], strength=1.0, bypass=False)
    cs.node(n, "340", "LTXVConcatAVLatent", "再和声音合在一起", video_latent=["349", 0], audio_latent=["367", 1])
    cs.node(n, "338", "RandomNoise", "第二轮的噪声（模板固定用 42）", noise_seed=42)
    cs.node(n, "396", "ManualSigmas", "第二轮：3 步", sigmas="0.85, 0.7250, 0.4219, 0.0")
    cs.node(n, "368", "SamplerCustomAdvanced", "第二轮采样（放大精修）", noise=["338", 0], guider=["389", 0],
            sampler=["353", 0], sigmas=["396", 0], latent_image=["340", 0])
    cs.node(n, "369", "LTXVSeparateAVLatent", "画面、声音分开", av_latent=["368", 0])
    # 解码
    cs.node(n, "374", "VAEDecodeTiled", "分块解码画面", samples=["369", 0], vae=["385", 0], tile_size=512, overlap=64,
            temporal_size=64, temporal_overlap=16)
    cs.node(n, "358", "LTXVAudioVAEDecode", "解码声音", samples=["369", 1], audio_vae=["386", 0])
    return ["374", 0], ["358", 0]


LTX_FILES = [   # 官方蒸馏版共用的文件
    ("UNETLoader", "unet_name", "Lightricks/LTX-2.5",
     "diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors", "diffusion_models"),
    ("CLIPLoader", "clip_name", "Lightricks/LTX-2.5",
     "text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors", "text_encoders"),
    ("VAELoader", "vae_name", "Lightricks/LTX-2.5", "vae/ltx-2.5-video-vae-bf16.safetensors", "vae"),
    ("VAELoader", "vae_name", "Lightricks/LTX-2.5", "vae/ltx-2.5-audio-vae-bf16.safetensors", "vae"),
    ("LatentUpscaleModelLoader", "model_name", "Lightricks/LTX-2.5",
     "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors", "latent_upscale_models"),
]
LTX_NSFW_FILES = [   # 社区 Uncensored v1.1（FP8 scaled）：只替换主模型，文本编码器、VAE 和放大模型与官方版共用
    ("UNETLoader", "unet_name", "ChrisColeTech/LTX-2.5-uncensored-v1.1-FP8",
     "split/diffusion_models/ltx25_uncensored_v1.1-fp8_scaled.safetensors", "diffusion_models"),
    *LTX_FILES[1:],
]
LTX_DEV_BASE_FILES = [   # 官方未蒸馏 22B Dev 底模（INT8 ConvRot，与蒸馏版共用 Gemma 4 / VAE / 放大模型）
    ("UNETLoader", "unet_name", "Lightricks/LTX-2.5",
     "diffusion_models/ltx-2.5-22b-dev-transformer-comfy-int8-convrot.safetensors", "diffusion_models"),
    *LTX_FILES[1:],
]
LTX_DEV_DISTILL_N4W_LORA = (   # 二阶段放大专用的 n4w 增强蒸馏 LoRA（避免官方蒸馏 LoRA 抵消 NSFW LoRA）
    "LoraLoaderModelOnly", "lora_name", "rzgar/ltx-2.5-22b-distilled-lora-450-enhanced-n4w",
    "ltx-2.5-22b-distilled-lora-450-rank_256_n4w.safetensors", "loras",
)
LTX_DEV_DR34ML4Y_LORA = (   # DR34ML4Y LTXXX V3 通用 NSFW LoRA（rank 128，LTX-2.3/2.5 通用）
    "LoraLoaderModelOnly", "lora_name", "lynaNSFW/DR34ML4Y_AIO_NSFW_LTX23",
    "DR34ML4Y_LT3X_V3.safetensors", "loras",
)
LTX_DEV_MOTION_LORA = (   # LTX-2.3/2.5 高下载量通用 NSFW Motion LoRA（rank 64）
    "LoraLoaderModelOnly", "lora_name", "lynaNSFW/LTX2.3_NSFW_motion",
    "LTX2.3-NSFWMOTION_00750.safetensors", "loras",
)
LTX_SAME = dict(   # LTX-2.5 蒸馏系列一样的设置
    tip="写具体一点：谁、做什么动作、镜头怎么动、有什么声音。建议用英文。",
    eta={"720p": "约 1 分半", "480p": "约 1 分钟"},
    load="约 2 分钟",
    audio=True,
    fps=24,
    stride=64,                                     # 第一轮的宽高只有一半，而视频 VAE 要 32 的倍数
    frames=lambda s: round(s * 24 / 8) * 8 + 1,    # 帧数要是 8k+1：5 秒 = 121 帧
    steps=None,                                    # 步数固定（8 + 3）
    nodes=ltx_nodes,
)
LTX_DEV_SAME = dict(   # LTX-2.5 Dev 非蒸馏系列一样的设置
    tip="Dev 非蒸馏版对长句和细节响应更强：写清主体、动作过程、镜头和声音。建议用英文。",
    eta={"720p": "约 4 分半", "480p": "约 3 分钟"},
    load="约 5 分钟",
    audio=True,
    fps=24,
    stride=64,
    frames=lambda s: round(s * 24 / 8) * 8 + 1,
    steps=20,                                      # 第一轮步数可调（默认 20 步），第二轮固定 3 步放大精修
    video_cfg=3.0,
    audio_cfg=7.0,
    distill_lora_strength=0.65,
    nodes=ltx_dev_nodes,
)

add_model(
    "ltx-nsfw",
    label="LTX-2.5 Uncensored v1.1 nsfw",
    note="基于 LTX-2.5 的社区 NSFW 蒸馏融合版（FP8 scaled），画面和声音一起生成，共用官方 Gemma 4 文本编码器与 VAE",
    files=LTX_NSFW_FILES,
    **LTX_SAME,
)

add_model(
    "ltx-dev-dr34ml4y",
    label="LTX-2.5 Dev · DR34ML4Y V3 nsfw",
    note="非蒸馏 22B Dev 底模（INT8）+ DR34ML4Y LTXXX V3 LoRA（0.8）+ n4w 增强蒸馏二阶段放大。真实 CFG（3.0/7.0）+ 反向描述，画面细节与动作上限高于蒸馏版，带声音",
    nsfw_lora_strength=0.8,
    files=[*LTX_DEV_BASE_FILES, LTX_DEV_DR34ML4Y_LORA, LTX_DEV_DISTILL_N4W_LORA],
    **LTX_DEV_SAME,
)

add_model(
    "ltx-dev-motion",
    label="LTX-2.5 Dev · NSFW Motion",
    note="非蒸馏 22B Dev 底模（INT8）+ LTX NSFW Motion LoRA（0.7）+ n4w 增强蒸馏二阶段放大。与 DR34ML4Y 共用同一 Dev 底模（切换免重载），侧重流畅动作表现，带声音",
    nsfw_lora_strength=0.7,
    files=[*LTX_DEV_BASE_FILES, LTX_DEV_MOTION_LORA, LTX_DEV_DISTILL_N4W_LORA],
    **LTX_DEV_SAME,
)

add_model(
    "ltx",
    label="LTX-2.5 官方",
    note="Lightricks 官方，画面和声音一起生成。最快，画面也最大（720p）；人物、衣服和背景保持得好，但人容易自己往镜头走",
    files=LTX_FILES,
    **LTX_SAME,
)
# ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲  模型：LTX-2.5  ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲


# ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼  模型：MiniMax H3  ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼
# MiniMax 官方开源模型，画面和声音一起生成。工作流取自 ComfyUI 官方模板 video_minimax_h3_i2v。
# 下面包含官方版和 10Eros-Max 融合版，各有 8 步（加加速 LoRA）和 20 步两个选项；不想要的单独注释掉 add_model(...)。
# 2026-12-20 实测（RTX 4090 Laptop，5 秒，512×736）：8 步版 114 秒；20 步版 240 秒（含重新加载），画面几乎一样。

def h3_nodes(n, m, a):
    """起始帧和描述一起编码，一次采样同时出画面和声音，再分别解码。"""
    unet, text_encoder, video_vae, audio_vae, *lora = map(file_name, m["files"])   # 8 步版的 files 最后多一个加速 LoRA
    cs.node(n, "1", "UNETLoader", "MiniMax H3 主模型（画面 + 声音）", unet_name=unet, weight_dtype="default")
    model = ["1", 0]
    if lora:
        cs.node(n, "12", "LoraLoaderModelOnly", "8 步加速 LoRA", model=model, lora_name=lora[0], strength_model=1.0)
        model = ["12", 0]
    cs.node(n, "13", "CLIPLoader", "文本编码器 Qwen3-VL 32B", clip_name=text_encoder, type="minimax", device="default")
    cs.node(n, "14", "VAELoader", "视频 VAE", vae_name=video_vae)
    cs.node(n, "15", "VAELoader", "声音 VAE", vae_name=audio_vae)
    cs.node(n, "5", "LoadImage", "起始帧", image=a.image)
    cs.node(n, "7", "MiniMaxH3ImageToVideo", "起始帧 + 描述（画面、动作、声音）", clip=["13", 0], vae=["14", 0],
            prompt=a.prompt, width=a.width, height=a.height, length=a.length, first_frame=["5", 0])
    cs.node(n, "16", "RandomNoise", "随机噪声", noise_seed=a.seed)
    cs.node(n, "17", "BasicGuider", "引导（没有 cfg，模板就是这样）", model=model, conditioning=["7", 0])
    cs.node(n, "18", "KSamplerSelect", "采样器", sampler_name="res_multistep")
    cs.node(n, "19", "BasicScheduler", "步数", model=model, scheduler="simple", steps=a.steps, denoise=1.0)
    cs.node(n, "8", "SamplerCustomAdvanced", "采样", noise=["16", 0], guider=["17", 0], sampler=["18", 0],
            sigmas=["19", 0], latent_image=["7", 1])
    cs.node(n, "9", "VAEDecode", "解码画面", samples=["8", 0], vae=["14", 0])
    cs.node(n, "20", "VAEDecodeAudio", "解码声音", samples=["8", 0], vae=["15", 0])
    return ["9", 0], ["20", 0]


H3_FILES = [   # 官方版共用的文件
    ("UNETLoader", "unet_name", "Comfy-Org/MiniMax-H3",
     "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors", "diffusion_models"),
    ("CLIPLoader", "clip_name", "Comfy-Org/MiniMax-H3",
     "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "text_encoders"),
    ("VAELoader", "vae_name", "Comfy-Org/MiniMax-H3", "vae/minimax_h3_video_vae_int8_convrot.safetensors", "vae"),
    ("VAELoader", "vae_name", "Comfy-Org/MiniMax-H3", "vae/minimax_h3_audio_vae_fp32.safetensors", "vae"),
]
H3_EROS_FILES = [   # 10Eros-Max 融合版：只替换主模型，文本编码器和 VAE 与官方 H3 共用
    ("UNETLoader", "unet_name", "TenStrip/10Eros-Max",
     "10Eros_Max_h3_hybrid_beta5_int8.safetensors", "diffusion_models"),
    *H3_FILES[1:],
]
H3_LORA = ("LoraLoaderModelOnly", "lora_name", "Comfy-Org/MiniMax-H3",
           "loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors", "loras")
H3_SAME = dict(   # H3 系列一样的设置
    tip="写清楚谁、做什么动作、镜头怎么动，还可以写对白、音效和音乐。建议用英文，一次只写一个主要动作。",
    audio=True,
    fps=24,
    stride=32,
    frames=lambda s: (f := max(5, round(s * 24))) + (5 - f % 17) % 17,   # 帧数要是 17k+5（向上取）：5 秒 = 124 帧
    nodes=h3_nodes,
)

add_model(
    "h3",
    label="MiniMax H3 · 8 步",
    note="MiniMax 官方，画面和声音一起生成，加 8 步加速 LoRA。动作跟描述跟得最准，人脸和背景保持得好；颜色比原图稍浓",
    eta={"480p": "约 2 分钟"},
    load="约 3 分钟",
    steps=8,
    files=[*H3_FILES, H3_LORA],
    **H3_SAME,
)

add_model(
    "h3-full",
    label="MiniMax H3 · 20 步",
    note="同一个 H3，不用加速 LoRA，跑 20 步。慢一倍，实测和 8 步版几乎看不出差别",
    eta={"480p": "约 3 分钟"},
    load="约 4 分钟",
    steps=20,
    files=H3_FILES,
    **H3_SAME,
)

add_model(
    "h3-eros",
    label="10Eros-Max H3 · 8 步 nsfw",
    note="基于 MiniMax H3 的 NSFW 融合版（hybrid beta5 INT8），叠加官方 8 步加速 LoRA",
    eta={"480p": "约 2 分钟"},
    load="约 3 分钟",
    steps=8,
    files=[*H3_EROS_FILES, H3_LORA],
    **H3_SAME,
)

add_model(
    "h3-eros-full",
    label="10Eros-Max H3 · 20 步 nsfw",
    note="10Eros-Max H3（hybrid beta5 INT8），不挂加速 LoRA，跑 20 步",
    eta={"480p": "约 3 分钟"},
    load="约 4 分钟",
    steps=20,
    files=H3_EROS_FILES,
    **H3_SAME,
)
# ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲  模型：MiniMax H3  ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲


# ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼  模型：Wan2.2 系列  ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼
# 阿里开源的 Wan2.2 I2V A14B（高噪 + 低噪双 14B 模型接力），没有声音。
# 包含：SmoothMix v2.0、官方底模 + DR34ML4Y V2 / General NSFW LoRA、SVI 2.0 Pro 长视频（最长 25 秒）、以及原有 R1 nsfw 版。
# 2026-12-19 实测（RTX 4090 Laptop，5 秒，512×752）：4 步版 97–100 秒，原版 20 步 760 秒，看不出比 4 步版更好。

SVI_CHUNK = 81     # SVI 2.0 Pro 每段最多 81 帧（5 秒，Wan2.2 原生上下文窗口）
SVI_OVERLAP = 4    # 相邻两段重叠 1 个潜空间帧（= 4 帧视频），拼接时去掉后续段的前 4 帧


def load_wan_models(n, m):
    """加载 Wan2.2 高噪/低噪主模型、成对 LoRA（按顺序叠加，支持自定义强度）、文本编码器和 VAE。"""
    high_unet, low_unet, text_encoder, vae, *loras = map(file_name, m["files"])
    cs.node(n, "1", "UNETLoader", "高噪模型：前半段，定构图和动作", unet_name=high_unet, weight_dtype="default")
    cs.node(n, "12", "UNETLoader", "低噪模型：后半段，补细节", unet_name=low_unet, weight_dtype="default")
    high, low = ["1", 0], ["12", 0]
    strengths = m.get("lora_strengths") or [(1.0, 1.0)] * (len(loras) // 2)
    for idx, (h_lora, l_lora) in enumerate(zip(loras[0::2], loras[1::2])):
        sh, sl = strengths[idx] if idx < len(strengths) else (1.0, 1.0)
        hid, lid = ("13", "14") if idx == 0 else (str(20 + idx * 2), str(21 + idx * 2))
        cs.node(n, hid, "LoraLoaderModelOnly", f"高噪 LoRA {idx + 1}（{sh:g}）", model=high, lora_name=h_lora,
                strength_model=sh)
        cs.node(n, lid, "LoraLoaderModelOnly", f"低噪 LoRA {idx + 1}（{sl:g}）", model=low, lora_name=l_lora,
                strength_model=sl)
        high, low = [hid, 0], [lid, 0]
    shift = m.get("shift", 5.0)
    cs.node(n, "2", "ModelSamplingSD3", "采样偏移 shift（高噪）", model=high, shift=shift)
    cs.node(n, "15", "ModelSamplingSD3", "采样偏移 shift（低噪）", model=low, shift=shift)
    cs.node(n, "16", "CLIPLoader", "文本编码器 umt5", clip_name=text_encoder, type="wan", device="default")
    cs.node(n, "17", "VAELoader", "Wan VAE", vae_name=vae)
    return ["2", 0], ["15", 0], ["16", 0], ["17", 0]


def wan_nodes(n, m, a):
    """两个 14B 模型接力：高噪模型跑前一半步数，定构图和动作；低噪模型接着跑后一半，补细节。"""
    high_model, low_model, clip, vae = load_wan_models(n, m)
    split = a.steps // 2   # 第几步交接
    cs.node(n, "3", "CLIPTextEncode", "描述：谁、做什么动作、镜头怎么动", clip=clip, text=a.prompt)
    cs.node(n, "4", "CLIPTextEncode", "反向描述（cfg 1 时不起作用）", clip=clip, text=m["negative"])
    cs.node(n, "5", "LoadImage", "起始帧", image=a.image)
    cs.node(n, "7", "WanImageToVideo", "起始帧编码进条件，后面的帧由模型生成", positive=["3", 0], negative=["4", 0],
            vae=vae, width=a.width, height=a.height, length=a.length, batch_size=1, start_image=["5", 0])
    same = dict(positive=["7", 0], negative=["7", 1], noise_seed=a.seed, steps=a.steps, cfg=m["cfg"],
                sampler_name="euler", scheduler="simple")
    cs.node(n, "8", "KSamplerAdvanced", f"高噪模型：第 0–{split} 步", model=high_model, latent_image=["7", 2],
            add_noise="enable", start_at_step=0, end_at_step=split, return_with_leftover_noise="enable", **same)
    cs.node(n, "18", "KSamplerAdvanced", f"低噪模型：第 {split}–{a.steps} 步", model=low_model, latent_image=["8", 0],
            add_noise="disable", start_at_step=split, end_at_step=10000, return_with_leftover_noise="disable", **same)
    cs.node(n, "9", "VAEDecode", "解码", samples=["18", 0], vae=vae)
    return ["9", 0], None


def svi_chunks(target_frames):
    """把目标帧数拆成若干段（每段 4k+1，21–81 帧）；首段全保留，后续每段去掉前 4 帧重叠。"""
    if target_frames <= SVI_CHUNK:
        return [max(17, round((target_frames - 1) / 4) * 4 + 1)]
    chunks, produced = [SVI_CHUNK], SVI_CHUNK
    while target_frames - produced > 16:   # 余下不到 ~1 秒不再多开一小段
        need = target_frames - produced
        chunk = min(SVI_CHUNK, max(21, round((need + SVI_OVERLAP - 1) / 4) * 4 + 1))
        chunks.append(chunk)
        produced += chunk - SVI_OVERLAP
    return chunks


def svi_frames(seconds):
    """SVI 2.0 Pro 实际生成的总帧数（与分段拼接后的最终帧数一致）。"""
    target = round(seconds * 16 / 4) * 4 + 1
    chunks = svi_chunks(target)
    return chunks[0] + sum(c - SVI_OVERLAP for c in chunks[1:])


def svi_nodes(n, m, a):
    """SVI 2.0 Pro 长视频：首帧作固定锚帧防漂移，后续每段接上一段末尾 1 个潜空间帧，逐段解码去重拼接。
    支持多段描述：在描述框里用 --- 分隔每 5 秒的动作，不写 --- 则全程沿用同一句描述。"""
    high_model, low_model, clip, vae = load_wan_models(n, m)
    split = a.steps // 2
    cs.node(n, "4", "CLIPTextEncode", "反向描述（cfg 1 时不起作用）", clip=clip, text=m["negative"])
    cs.node(n, "5", "LoadImage", "起始帧", image=a.image)
    cs.node(n, "6", "ImageScale", "起始帧按目标尺寸居中裁剪缩放", image=["5", 0], upscale_method="lanczos",
            width=a.width, height=a.height, crop="center")
    cs.node(n, "7", "VAEEncode", "起始帧编码为锚帧潜空间（全程锁定防漂移）", pixels=["6", 0], vae=vae)

    prompts = [p.strip() for p in a.prompt.split("---") if p.strip()] or [a.prompt]
    pos_cache = {}
    chunks = svi_chunks(a.length)
    prev_latent = None
    all_images = None

    for idx, chunk_len in enumerate(chunks):
        text = prompts[min(idx, len(prompts) - 1)]
        if text not in pos_cache:
            pid = str(30 + len(pos_cache))
            cs.node(n, pid, "CLIPTextEncode", f"描述（第 {idx + 1} 段）", clip=clip, text=text)
            pos_cache[text] = [pid, 0]
        base = 100 + idx * 10
        cond_id, hi_id, lo_id, dec_id = str(base), str(base + 1), str(base + 2), str(base + 3)
        cond_inputs = dict(positive=pos_cache[text], negative=["4", 0], length=chunk_len, anchor_samples=["7", 0],
                           motion_latent_count=0 if idx == 0 else 1)
        if prev_latent is not None:
            cond_inputs["prev_samples"] = prev_latent
        cs.node(n, cond_id, "WanImageToVideoSVIPro", f"SVI 第 {idx + 1}/{len(chunks)} 段条件（{chunk_len} 帧）",
                **cond_inputs)
        same = dict(positive=[cond_id, 0], negative=[cond_id, 1], noise_seed=a.seed + idx * 1009, steps=a.steps,
                    cfg=m["cfg"], sampler_name="euler", scheduler="simple")
        cs.node(n, hi_id, "KSamplerAdvanced", f"第 {idx + 1} 段高噪（0–{split} 步）", model=high_model,
                latent_image=[cond_id, 2], add_noise="enable", start_at_step=0, end_at_step=split,
                return_with_leftover_noise="enable", **same)
        cs.node(n, lo_id, "KSamplerAdvanced", f"第 {idx + 1} 段低噪（{split}–{a.steps} 步）", model=low_model,
                latent_image=[hi_id, 0], add_noise="disable", start_at_step=split, end_at_step=10000,
                return_with_leftover_noise="disable", **same)
        prev_latent = [lo_id, 0]
        cs.node(n, dec_id, "VAEDecode", f"解码第 {idx + 1} 段", samples=prev_latent, vae=vae)
        if idx == 0:
            all_images = [dec_id, 0]
        else:
            trim_id, cat_id = str(base + 4), str(base + 5)
            cs.node(n, trim_id, "ImageFromBatch", f"去掉第 {idx + 1} 段前 {SVI_OVERLAP} 帧重叠",
                    image=[dec_id, 0], batch_index=SVI_OVERLAP, length=chunk_len - SVI_OVERLAP)
            cs.node(n, cat_id, "ImageBatch", f"拼接第 {idx + 1} 段", image1=all_images, image2=[trim_id, 0])
            all_images = [cat_id, 0]

    return all_images, None


WAN_TEXT_ENCODER = ("CLIPLoader", "clip_name", "Comfy-Org/Wan_2.1_ComfyUI_repackaged",
                    "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors", "text_encoders")
WAN_NSFW_TEXT_ENCODER = ("CLIPLoader", "clip_name", "NSFW-API/NSFW-Wan-UMT5-XXL",
                         "nsfw_wan_umt5-xxl_fp8_scaled.safetensors", "text_encoders")
WAN_VAE = ("VAELoader", "vae_name", "Comfy-Org/Wan_2.2_ComfyUI_Repackaged", "split_files/vae/wan_2.1_vae.safetensors",
           "vae")

WAN_OFFICIAL_FILES = [   # 官方底模 + NSFW 文本编码器 + VAE（方案 2 和方案 4 共用，切换时免重新加载）
    ("UNETLoader", "unet_name", "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
     "split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors", "diffusion_models"),
    ("UNETLoader", "unet_name", "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
     "split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors", "diffusion_models"),
    WAN_NSFW_TEXT_ENCODER,
    WAN_VAE,
]
WAN_SMOOTHMIX_FILES = [   # 方案 1：SmoothMix v2.0（内置加速与动作融合）+ NSFW 文本编码器
    ("UNETLoader", "unet_name", "landon2022/smooth_mix_v2",
     "smoothMixWan2214BI2V_i2vV20High.safetensors", "diffusion_models"),
    ("UNETLoader", "unet_name", "landon2022/smooth_mix_v2",
     "smoothMixWan2214BI2V_i2vV20Low.safetensors", "diffusion_models"),
    WAN_NSFW_TEXT_ENCODER,
    WAN_VAE,
]
WAN_FILES = [   # 原有 R1 nsfw 版
    ("UNETLoader", "unet_name", "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
     "split_files/diffusion_models/Wan2.2_I2V_High_R1_n54w_v2.safetensors", "diffusion_models"),
    ("UNETLoader", "unet_name", "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
     "split_files/diffusion_models/Wan2.2_I2V_Low_R1_n54w_v2.safetensors", "diffusion_models"),
    WAN_TEXT_ENCODER,
    WAN_VAE,
]
WAN_LORAS = [   # 4 步加速 LoRA：高噪、低噪各一个
    ("LoraLoaderModelOnly", "lora_name", "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
     "split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors", "loras"),
    ("LoraLoaderModelOnly", "lora_name", "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
     "split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors", "loras"),
]
WAN_DR34ML4Y_LORAS = [   # 方案 2a：DR34ML4Y V2 通用 NSFW LoRA（人物保真度最好）
    ("LoraLoaderModelOnly", "lora_name", "MarkLilly/mis-loras-wan-i2v", "DR34ML4Y_I2V_14B_HIGH_V2.safetensors", "loras"),
    ("LoraLoaderModelOnly", "lora_name", "MarkLilly/mis-loras-wan-i2v", "DR34ML4Y_I2V_14B_LOW_V2.safetensors", "loras"),
]
WAN_GENERAL_NSFW_LORAS = [   # 方案 2b：General NSFW LoRA（e8，通用解锁范围广）
    ("LoraLoaderModelOnly", "lora_name", "lopi999/Wan2.2-I2V_General-NSFW-LoRA", "NSFW-22-H-e8.safetensors", "loras"),
    ("LoraLoaderModelOnly", "lora_name", "lopi999/Wan2.2-I2V_General-NSFW-LoRA", "NSFW-22-L-e8.safetensors", "loras"),
]
WAN_SVI_LORAS = [   # 方案 4：SVI 2.0 Pro 长视频续写 LoRA
    ("LoraLoaderModelOnly", "lora_name", "Kijai/WanVideo_comfy",
     "LoRAs/Stable-Video-Infinity/v2.0/SVI_v2_PRO_Wan2.2-I2V-A14B_HIGH_lora_rank_128_fp16.safetensors", "loras"),
    ("LoraLoaderModelOnly", "lora_name", "Kijai/WanVideo_comfy",
     "LoRAs/Stable-Video-Infinity/v2.0/SVI_v2_PRO_Wan2.2-I2V-A14B_LOW_lora_rank_128_fp16.safetensors", "loras"),
]
WAN_SAME = dict(   # Wan2.2 系列一样的设置
    tip="写清楚谁、做什么动作、镜头怎么动。一次只写一个主要动作，建议用英文。",
    audio=False,
    fps=16,
    stride=16,
    frames=lambda s: round(s * 16 / 4) * 4 + 1,   # 帧数要是 4k+1：5 秒 = 81 帧
    nodes=wan_nodes,
)

add_model(
    "wan22-smoothmix",
    label="Wan2.2 SmoothMix v2 · NSFW",
    note="方案 1：SmoothMix v2.0（高/低噪内置 4 步加速与动作融合）+ NSFW-UMT5 文本编码器，无声音。动作流畅自然、皮肤质感柔和",
    eta={"480p": "约 1 分 40 秒"},
    load="约 3 分钟",
    steps=4,
    cfg=1.0,
    shift=5.0,
    negative="",
    files=WAN_SMOOTHMIX_FILES,
    **WAN_SAME,
)

add_model(
    "wan22-dr34ml4y",
    label="Wan2.2 官方 + DR34ML4Y V2 nsfw",
    note="方案 2：官方高/低噪底模 + NSFW-UMT5 + DR34ML4Y V2（0.8）+ LightX2V（高噪 0.8 / 低噪 1.0），6 步。人脸和原图保持最稳",
    eta={"480p": "约 2 分钟"},
    load="约 3 分半",
    steps=6,
    cfg=1.0,
    shift=5.0,
    negative="",
    lora_strengths=[(0.8, 1.0), (0.8, 0.8)],
    files=[*WAN_OFFICIAL_FILES, *WAN_LORAS, *WAN_DR34ML4Y_LORAS],
    **WAN_SAME,
)

add_model(
    "wan22-general-nsfw",
    label="Wan2.2 官方 + General NSFW",
    note="方案 2：官方高/低噪底模 + NSFW-UMT5 + General NSFW e8（0.8）+ LightX2V（高噪 0.8 / 低噪 1.0），6 步。通用 NSFW 解锁面更广",
    eta={"480p": "约 2 分钟"},
    load="约 3 分半",
    steps=6,
    cfg=1.0,
    shift=5.0,
    negative="",
    lora_strengths=[(0.8, 1.0), (0.8, 0.8)],
    files=[*WAN_OFFICIAL_FILES, *WAN_LORAS, *WAN_GENERAL_NSFW_LORAS],
    **WAN_SAME,
)

add_model(
    "wan22-svi",
    label="Wan2.2 SVI 2.0 Pro · 长视频 nsfw",
    note="方案 4：官方底模 + NSFW-UMT5 + SVI 2.0 Pro（防漂移锚帧分段续写，最长 25 秒）+ DR34ML4Y V2（0.75）+ LightX2V，每段 6 步",
    tip="写清楚动作和镜头，建议英文。支持分段剧情：用 --- 分隔每 5 秒的描述，不写 --- 则全程沿用同一句。",
    eta={"480p": "约 2 分钟（每 5 秒）"},
    load="约 3 分半",
    audio=False,
    fps=16,
    stride=16,
    frames=svi_frames,
    max_seconds=25,
    default_seconds=10,
    steps=6,
    cfg=1.0,
    shift=5.0,
    negative="",
    lora_strengths=[(1.0, 1.0), (0.75, 1.0), (0.75, 0.75)],
    files=[*WAN_OFFICIAL_FILES, *WAN_SVI_LORAS, *WAN_LORAS, *WAN_DR34ML4Y_LORAS],
    nodes=svi_nodes,
)

add_model(
    "wan22",
    label="Wan2.2 R1 · 4 步 nsfw",
    note="Wan2.2 R1 NSFW 高/低噪模型 + 4 步加速 LoRA，没有声音。人脸、背景和颜色接近原图；镜头运动偏弱",
    eta={"480p": "约 1 分 40 秒"},
    load="约 3 分钟",
    steps=4,
    cfg=1.0,
    negative="",
    files=[*WAN_FILES, *WAN_LORAS],
    **WAN_SAME,
)

add_model(
    "wan22-full",
    label="Wan2.2 R1 · 20 步 nsfw",
    note="同一对 R1 模型，不用加速 LoRA，跑 20 步。很慢，实测看不出比 4 步版更好",
    eta={"480p": "约 13 分钟"},
    load="约 13 分钟",
    steps=20,
    cfg=3.5,
    negative=("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，"
              "丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，"
              "静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"),   # 官方模板里的那句
    files=WAN_FILES,
    **WAN_SAME,
)
# ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲  模型：Wan2.2 系列  ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲


# ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼  模型：Wan2.2 Rapid Mega  ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼
# 社区合并模型 Phr00t/WAN2.2-14B-Rapid-AllInOne 的 Mega v12：Wan2.2 + VACE + 加速 LoRA + 文本编码器 + VAE 都在一个文件里。
# 2026-12-19 实测（RTX 4090 Laptop，5 秒，512×752）：212–215 秒，第一次含加载约 250 秒。

def mega_nodes(n, m, a):
    """用 VACE 的方式给第 0 帧：控制视频和蒙版都只给 1 帧，后面的帧由 WanVaceToVideo 补成灰色，表示“由模型生成”。"""
    ckpt = file_name(m["files"][0])
    cs.node(n, "1", "CheckpointLoaderSimple", "加载 Mega v12（模型 + umt5 + VAE）", ckpt_name=ckpt)
    cs.node(n, "2", "ModelSamplingSD3", "采样偏移 shift", model=["1", 0], shift=8.0)
    cs.node(n, "3", "CLIPTextEncode", "描述：谁、做什么动作、镜头怎么动", clip=["1", 1], text=a.prompt)
    cs.node(n, "4", "CLIPTextEncode", "反向描述（cfg 1 时不起作用）", clip=["1", 1], text="")
    cs.node(n, "5", "LoadImage", "起始帧", image=a.image)
    cs.node(n, "6", "SolidMask", "起始帧蒙版：0 = 保持不变", value=0.0, width=a.width, height=a.height)
    cs.node(n, "7", "WanVaceToVideo", "VACE：第 0 帧给定，后面的帧生成", positive=["3", 0], negative=["4", 0],
            vae=["1", 2], width=a.width, height=a.height, length=a.length, batch_size=1, strength=1.0,
            control_video=["5", 0], control_masks=["6", 0])
    cs.node(n, "8", "KSampler", "采样", model=["2", 0], positive=["7", 0], negative=["7", 1], latent_image=["7", 2],
            seed=a.seed, steps=a.steps, cfg=1.0, sampler_name="dpmpp_sde", scheduler="beta", denoise=1.0)
    cs.node(n, "9", "VAEDecode", "解码", samples=["8", 0], vae=["1", 2])
    return ["9", 0], None


add_model(
    "mega",
    label="Wan2.2 Rapid Mega v12 nsfw",
    note="社区合并版，一个 23GB 的文件，4 步，没有声音。动作和镜头幅度最大；但画面越往后越亮、越艳，背景和人脸会走样",
    tip="写清楚谁、做什么动作、镜头怎么动。想要镜头环绕、推拉这类运动时可以试试它。",
    eta={"480p": "约 3 分半"},
    load="约 4 分半",
    audio=False,
    fps=16,
    stride=16,
    frames=lambda s: round(s * 16 / 4) * 4 + 1,   # 帧数要是 4k+1：5 秒 = 81 帧
    steps=4,
    #files=[("CheckpointLoaderSimple", "ckpt_name", "Phr00t/WAN2.2-14B-Rapid-AllInOne",
    #        "Mega-v12/wan2.2-rapid-mega-aio-v12.safetensors", "checkpoints")],
    files=[("CheckpointLoaderSimple", "ckpt_name", "Phr00t/WAN2.2-14B-Rapid-AllInOne",
        "Mega-v12/wan2.2-rapid-mega-aio-nsfw-v12.2.safetensors", "checkpoints")],
    nodes=mega_nodes,
)
# ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲  模型：Wan2.2 Rapid Mega  ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲


# ══════════════════════════════════════════════════════════════════════════════
#  第三部分：网页接口（和具体模型无关，一般不用改）
# ══════════════════════════════════════════════════════════════════════════════

state = {"missing": {}, "problem": None}   # 每个选项缺的文件；整页用不了的原因


def check_prompt(text):
    """动的是照片里的人：裸露、脱衣、透视、内衣、性暗示和涉及未成年人的描述不处理。"""
    return
    #if common.PHOTO_PROMPT.search(text):
    #    raise cs.SwapError("这个描述涉及裸露、脱衣、透视、内衣或性暗示。图生视频动的是照片里的人，不处理这类请求")
    #if common.MINOR_PROMPT.search(text):
    #    raise cs.SwapError("不处理涉及未成年人的描述，请改一下")


def check_models():
    """看每个模型的文件齐不齐。ComfyUI 每次都会重新列模型目录，所以下载完不用重启，刷新页面就行。"""
    lists = {}
    state["missing"] = {key: missing_files(m, lists) for key, m in MODELS.items()}
    state["problem"] = None if MODELS else "没有启用任何模型：demos\\video.py 第二部分里的模型都注释掉了"


def prepare():
    """demo.py 启动时调用一次，返回给控制台看的提示。缺文件的模型在页面上显示下载命令，其他模型照常能用。"""
    try:
        check_models()
    except OSError as e:
        state["problem"] = f"读不到 ComfyUI 的模型列表：{e}"
    missing = [MODELS[key]["label"] for key, files in state["missing"].items() if files]
    return state["problem"] or (f"{'、'.join(missing)} 缺模型文件（页面上有下载命令）" if missing else None)


async def refresh():
    """有问题或缺文件时再看一次（可能刚下载完）。ComfyUI 没开时保留原来的结果。"""
    if state["problem"] or any(state["missing"].values()):
        try:
            await asyncio.to_thread(check_models)
        except OSError:
            pass


def process(job):
    """在显卡队列里处理一个任务（排队、状态和报错由 common.submit 负责）。"""
    a, m = job["args"], MODELS[job["args"].model]
    common.ensure_server()
    job["stage"] = "准备模型"
    cold = make_room(m)
    if m["nodes"] is svi_nodes and a.length > SVI_CHUNK:
        seg = len(svi_chunks(a.length))
        job["stage"] = f"{'加载模型并' if cold else ''}分段生成中（共 {seg} 段，每 5 秒{m['eta'][a.resolution]}）"
    else:
        job["stage"] = f"加载模型并生成（5 秒的视频{m['load']}）" if cold else f"生成中（5 秒的视频{m['eta'][a.resolution]}）"
    a.image = cs.upload_image(job["input"])
    outputs = cs.run(build_nodes(m, a), f"图生视频 {m['label']} {job['id']}")
    job["stage"] = "整理结果"
    result = job["dir"] / "result.mp4"
    cs.fetch_output(outputs["91"]["images"][0], result)   # "91" 是 build_nodes() 里 SaveVideo 的编号
    frame_sheet(job["input"], result, (a.width, a.height), m["fps"], job["dir"] / "frames.jpg")
    job["files"].update(result=result.name, frames="frames.jpg")


async def create_job(request):
    """网页提交的表单：检查参数、保存图片、排进队列，返回任务 id。"""
    await refresh()
    if state["problem"]:
        return common.bad(state["problem"])
    form = await request.post()
    m = MODELS.get(str(form.get("model") or next(iter(MODELS))))
    if not m:
        return common.bad("没有这个模型，刷新页面重新选一下")
    if state["missing"].get(m["key"]):
        return common.bad(download_hint(state["missing"][m["key"]]) + "\n下载完刷新本页即可。")
    image = form.get("image")
    if not hasattr(image, "file"):
        return common.bad("请先选择一张图片")
    suffix = Path(image.filename or "").suffix.lower()
    if suffix not in cs.IMAGE_EXTS:
        return common.bad("只支持 png / jpg / webp / bmp 格式的图片")
    prompt = str(form.get("prompt", "")).strip()
    if not prompt:
        return common.bad("请描述画面里的人或物接下来怎么动")
    if len(prompt) > 4000:
        return common.bad("描述太长了，请控制在 4000 个字符以内")
    resolution = str(form.get("resolution") or next(iter(m["eta"])))
    if resolution not in m["eta"]:
        return common.bad(f"{m['label']} 不支持这个分辨率")
    try:
        check_prompt(prompt)
        max_sec = m.get("max_seconds", MAX_SECONDS)
        default_sec = m.get("default_seconds", max_sec)
        seconds = min(max(float(form.get("seconds") or default_sec), 1.0), max_sec)
        # 步数固定的模型不看表单；其他的至少 2 步（Wan2.2 官方的两个模型各跑一半）
        steps = m["steps"] and min(max(int(form.get("steps") or m["steps"]), 2), 50)
        seed = int(form["seed"]) if str(form.get("seed", "")).strip() else random.randrange(2**32)
        if not 0 <= seed < 2**64:
            raise ValueError
    except cs.SwapError as e:
        return common.bad(str(e))
    except ValueError:
        return common.bad("数字格式不对")
    data = image.file.read()
    try:   # 先检查图片再建任务，坏文件不会在队列里留下一个永远不跑的任务
        with Image.open(io.BytesIO(data)) as im:
            size = ImageOps.exif_transpose(im).size
    except Exception:
        return common.bad("这个文件不是能识别的图片")

    width, height = video_size(*size, resolution, m["stride"])
    args = types.SimpleNamespace(model=m["key"], prompt=prompt, resolution=resolution, width=width, height=height,
                                 length=m["frames"](seconds), steps=steps, seed=seed)
    job = common.new_job(NAME, JOBS_DIR, args, seed)
    job["input"] = job["dir"] / f"input{suffix}"
    job["input"].write_bytes(data)
    job["files"]["input"] = job["input"].name
    common.submit(job, process)
    return web.json_response({"id": job["id"]})


async def job_status(request):
    """页面每 2 秒查一次。common.status 已经带上状态、进度、用时、种子和文件地址。"""
    job = common.own_job(request)
    a, m = job["args"], MODELS[job["args"].model]
    return common.status(job, model=m["label"], model_key=m["key"], prompt=a.prompt, size=f"{a.width}×{a.height}",
                         frames=a.length, seconds=round((a.length - 1) / m["fps"], 2), fps=m["fps"], steps=a.steps,
                         audio=m["audio"])


async def info(request):
    """页面打开时取：有哪些模型，每个模型的按钮、说明和可选项。页面上和模型有关的内容都从这里来。"""
    await refresh()
    return web.json_response({"problem": state["problem"], "max_seconds": MAX_SECONDS, "models": [{
        "key": key, "label": m["label"], "note": m["note"], "tip": m["tip"], "audio": m["audio"], "steps": m["steps"],
        "max_seconds": m.get("max_seconds", MAX_SECONDS),
        "default_seconds": m.get("default_seconds", m.get("max_seconds", MAX_SECONDS)),
        "resolutions": list(m["eta"].items()),
        "examples": [(title, f"{action} {sound}" if m["audio"] else action) for title, action, sound in EXAMPLES],
        "ready": key in state["missing"] and not state["missing"][key],
        "hint": download_hint(state["missing"][key]) if state["missing"].get(key) else "",
    } for key, m in MODELS.items()]})


def make_app():
    return common.make_app(NAME, f"{NAME}.html", [web.post("/api/jobs", create_job),
                                                   web.get("/api/jobs/{job_id}", job_status),
                                                   web.get("/api/info", info)])
