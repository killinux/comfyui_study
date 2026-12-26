"""图生视频：给一张图当第一帧，按描述生成后面的视频（只用 ComfyUI 原生节点）。用 --model 选模型：

  wan22       Wan2.2 I2V A14B 官方版 + lightx2v 4 步加速 LoRA（默认；ComfyUI 官方模板 video_wan2_2_14B_i2v）
              ① 两个 14B 模型接力：高噪模型从纯噪声开始定构图和动作（前一半步数），低噪模型接着补细节（后一半）
              ② 起始帧由 WanImageToVideo 编码后拼进条件里，文本编码器 umt5 和 VAE 单独加载
              ③ 4 步、cfg 1、euler / simple、shift 5，第 0–2 步高噪、第 2–4 步低噪（模板打开 4 步 LoRA 时的设置）
  mega        Wan2.2 Rapid AIO Mega v12（社区合并版）
              ① 一个 checkpoint 文件里同时有视频模型（Wan2.2 + VACE）、文本编码器（umt5）和 VAE
              ② 起始帧按目标尺寸居中裁剪、缩放，作为第 0 帧；蒙版为 0，表示这一帧保持不变
              ③ VACE：控制视频只给 1 帧，WanVaceToVideo 会把后面的帧补成灰色、蒙版补成 1，也就是“这些帧由模型生成”
              ④ 4 步、cfg 1、dpmpp_sde / beta、shift 8（模型作者推荐的设置）
  wan22-full  同一对官方模型、不加速：20 步、cfg 3.5、第 10 步交接（模板的默认设置），慢很多
  h3          MiniMax H3 官方版 + 8 步加速 LoRA（ComfyUI 官方模板 video_minimax_h3_i2v 打开 Lightning LoRA 时）
              ① 一个模型同时生成画面和声音；文本编码器是 Qwen3-VL 32B，视频、声音各有一个 VAE
              ② 起始帧交给 MiniMaxH3ImageToVideo；采样用 SamplerCustomAdvanced + BasicGuider（没有 cfg）、
                 res_multistep / simple；每秒 24 帧，帧数是 17 的倍数加 5（5 秒 = 124 帧），宽高取 32 的倍数
  h3-full     同一个 H3、不加速：20 步（模板的默认设置）
  h3-eros     10Eros-Max H3（hybrid beta5 INT8）+ 8 步加速 LoRA
  h3-eros-full 同一个 10Eros-Max H3、不加速：20 步
Wan 的三个最后解码成 16 帧/秒的 mp4，H3 是 24 帧/秒、带声音；再抽几帧和原图拼成一张预览图。
H3 2026-12-20 实测（同一张图、种子 42、512×736）：8 步版 5 秒的视频 114 秒，和 Wan2.2 官方 4 步版差不多快；
把手从口袋里拿出来挥手、说了一声 “Hi!”，脸和背景没变，颜色比原图稍浓但全程稳定；20 步版慢一倍，画面几乎一样。
它的权重要占约 40GB 内存；文本编码器是 nvfp4，40 系没有 FP4，ComfyUI 模拟着算，实测文本编码约 25 秒。
2026-12-19 实测（同一张图、同一个种子、三种动作，见 html/i2v-compare.html）：官方 4 步版最快，人脸、背景和色调
最接近原图，但镜头运动弱；Mega 动作和镜头幅度大，但画面越往后越亮、越艳，背景和人脸也会走样；原版 20 步慢 7 倍多，
看不出比 4 步版更好。

在 E:\\code\\othercode\\comfyui_study 下运行：
  .venv\\Scripts\\python.exe i2v.py 图片 --prompt "The man smiles and walks slowly toward the camera"
  .venv\\Scripts\\python.exe i2v.py 图片 --prompt "..." --model mega --seed 42
  .venv\\Scripts\\python.exe i2v.py 图片 --prompt "..." --model h3-eros --seed 42
  .venv\\Scripts\\python.exe i2v.py 图片 --prompt "..." --seconds 3 --seed 42
  .venv\\Scripts\\python.exe i2v.py 图片 --prompt "..." --export-workflow workflows\\i2v     另存一份 API 格式工作流

ComfyUI 没在运行时会自动在后台启动，跑完自动关闭。描述请用英文，写清楚“谁、做什么动作、镜头怎么动”。
换模型时程序会先请 ComfyUI 卸掉上一个模型，不让两套大模型同时占着内存和显存。
模型文件缺哪个，程序会打印对应的下载命令（都用 fetch_model.py，sha256 校验）：
  wan22  Comfy-Org/Wan_2.2_ComfyUI_Repackaged 的 I2V 高噪、低噪模型（各 13.3GB）和两个 4 步 LoRA（各 1.1GB）；
         umt5 文本编码器和 Wan VAE 和视频换装共用
  mega   Phr00t/WAN2.2-14B-Rapid-AllInOne 的 Mega-v12（23GB）
  h3     Comfy-Org/MiniMax-H3 的主模型（int8，20GB）、8 步 LoRA（1.9GB）、文本编码器（nvfp4，15.7GB）、
         视频 VAE（int8，2.8GB）和声音 VAE（0.6GB）
"""
import argparse
import json
import math
import random
import sys
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

from PIL import Image, ImageDraw, ImageFont, ImageOps

import clothes_swap as cs
from demos import common

FPS = 16                                            # Wan 训练用的帧率
AREAS = {"480p": 832 * 480, "720p": 1280 * 720}     # 按画面面积定尺寸，横图竖图都一样大
MP4 = {"format": "mp4", "format.codec": "h264", "format.codec.encoding": "re-encode", "format.codec.encoding.crf": 16.0}
SAVE = "11"                                         # SaveVideo 的节点编号，两种工作流都一样，取结果用

WAN22_REPO = "Comfy-Org/Wan_2.2_ComfyUI_Repackaged"
#HIGH = "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors"
#LOW = "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors"
HIGH = "Wan2.2_I2V_High_R1_n54w_v2.safetensors"
LOW = "Wan2.2_I2V_Low_R1_n54w_v2.safetensors"
LORA_HIGH = "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors"
LORA_LOW = "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors"
TEXT_ENCODER = "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
VAE = "wan_2.1_vae.safetensors"     # Wan2.2 的 14B 模型用的还是 2.1 的 VAE（5B 才换成 wan2.2_vae）
# Wan 官方的负面描述（模板里的那句）；cfg 为 1 时用不到，wan22-full 的 cfg 3.5 才起作用
NEGATIVE = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，"
            "丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，"
            "静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走")

# MiniMax H3 官方版（Comfy-Org 转好的 ComfyUI 格式），文件名和官方模板 video_minimax_h3_i2v 一样
H3_REPO = "Comfy-Org/MiniMax-H3"
H3_UNET = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"        # fl2va = 首帧 / 尾帧生成视频 + 声音
H3_10EROS = "10Eros_Max_h3_hybrid_beta5_int8.safetensors"           # 社区 NSFW 融合版（hybrid beta5 INT8）
H3_TURBO = "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"   # 8 步加速 LoRA（lightx2v 做的）
H3_TEXT_ENCODER = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
H3_VIDEO_VAE = "minimax_h3_video_vae_int8_convrot.safetensors"
H3_AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"

MODELS = {  # 第一个是默认。eta：模型已经加载时 5 秒视频的用时；load：要先加载模型时
    # 用时是 2026-12-19 在 RTX 4090 Laptop（16GB）上实测的：512×752、81 帧、种子 42，三种动作各一段
    "wan22": {
        "label": "Wan2.2 I2V 官方 · 4 步", "short": "官方 4 步",
        "note": "官方高噪 + 低噪两个 14B 模型接力，加 lightx2v 4 步加速 LoRA。最快，人脸、背景和色调最接近原图；镜头运动弱",
        "unets": (HIGH, LOW), "loras": (LORA_HIGH, LORA_LOW),
        "steps": 4, "cfg": 1.0, "sampler": "euler", "scheduler": "simple", "shift": 5.0,
        "resolutions": ("480p",),
        # 已加载时 97–100 秒。两个模型各跑 2 步，每个阶段约 33 秒（其中约 10 秒是把模型搬进显存），其余是文本编码、
        # 图片编码和视频解码。换模型后的第一段要从硬盘读两个模型，多花 0.5–1.5 分钟（文件还在系统缓存里时 127 秒）
        "eta": "5 秒的视频约 1 分 40 秒", "load": "先加载两个 13GB 的模型，5 秒的视频约 3 分钟",
    },
    "mega": {
        "label": "Wan2.2 Rapid Mega v12", "short": "Mega",
        "note": "社区合并版：Wan2.2 + VACE + 加速 LoRA 合成一个 23GB 的文件，4 步。动作和镜头幅度大；画面越往后越亮、越艳，"
                "背景和人脸会走样",
        "ckpt": "wan2.2-rapid-mega-aio-v12.safetensors",
        "steps": 4, "cfg": 1.0, "sampler": "dpmpp_sde", "scheduler": "beta", "shift": 8.0,
        "resolutions": ("480p", "720p"),
        # 已加载时 212–215 秒（dpmpp_sde 每步算两次），第一次含加载约 250 秒；1 秒的视频也要 1.5 分钟，
        # 因为每次描述不同，文本编码器都要重新跑一遍，再加上图片编码和视频解码
        "eta": "5 秒的视频约 3 分半", "load": "先加载 23GB 的模型，5 秒的视频约 4 分半",
    },
    "wan22-full": {
        "label": "Wan2.2 I2V 官方 · 原版 20 步", "short": "官方 20 步",
        "note": "同一对官方模型，不加速：20 步、cfg 3.5（官方模板的默认设置）。很慢，实测看不出比 4 步版更好",
        "unets": (HIGH, LOW), "loras": None, "negative": NEGATIVE,
        "steps": 20, "cfg": 3.5, "sampler": "euler", "scheduler": "simple", "shift": 5.0,
        "resolutions": ("480p",),
        # 实测 759–761 秒（含加载）：cfg 大于 1 时每步要算两次（带描述、带反向描述各一次），每步约 36 秒
        "eta": "5 秒的视频约 13 分钟", "load": "先加载两个 13GB 的模型，5 秒的视频约 13 分钟",
    },
    # 下面是 MiniMax H3 系列（kind 为 h3，工作流见 h3_nodes()）。fps / multiple 不写时是 Wan 的 16 帧/秒、16 的倍数
    "h3": {
        "label": "MiniMax H3 官方 · 8 步", "short": "H3 8 步",
        "note": "MiniMax 官方开源模型（Artificial Analysis 开源图生视频榜第一），画面和声音一起生成：描述里可以写对白、"
                "音效和音乐。每秒 24 帧，加 8 步加速 LoRA。动作跟得准，人脸和背景保持得好；颜色比原图稍浓，但全程稳定",
        "kind": "h3", "unet": H3_UNET, "lora": H3_TURBO, "fps": 24, "multiple": 32,
        "steps": 8, "cfg": 1.0, "sampler": "res_multistep", "scheduler": "simple", "shift": None,
        "resolutions": ("480p",),   # 约 0.4 百万像素，和官方模板的默认一样；H3 原生是 768p，没有在这台机器上试过
        # 2026-12-20 实测（512×736、124 帧、种子 42）：已加载时 114 秒，其中采样 72 秒（每步 8–9 秒），其余是文本编码和
        # 解码；换模型后的第一段多花约 50 秒（文件在系统缓存里时）。2 秒的视频含加载 87 秒，每步约 3 秒
        "eta": "5 秒的视频约 2 分钟", "load": "先加载约 42GB 的模型，5 秒的视频约 3 分钟",
    },
    "h3-full": {
        "label": "MiniMax H3 官方 · 原版 20 步", "short": "H3 20 步",
        "note": "同一个官方 H3，不加速：20 步（官方模板的默认设置），用时约两倍。实测和 8 步版几乎看不出差别",
        "kind": "h3", "unet": H3_UNET, "lora": None, "fps": 24, "multiple": 32,
        "steps": 20, "cfg": 1.0, "sampler": "res_multistep", "scheduler": "simple", "shift": None,
        "resolutions": ("480p",),
        # 实测 240 秒（含重新加载）：采样 150 秒（每步 7.5 秒）。同一个种子，画面和 8 步版几乎一样
        "eta": "5 秒的视频约 3 分钟", "load": "先加载约 40GB 的模型，5 秒的视频约 4 分钟",
    },
    "h3-eros": {
        "label": "10Eros-Max H3 · 8 步", "short": "10Eros 8 步",
        "note": "基于 MiniMax H3 的 NSFW 融合版（hybrid beta5 INT8），叠加官方 8 步加速 LoRA",
        "kind": "h3", "unet": H3_10EROS, "lora": H3_TURBO, "fps": 24, "multiple": 32,
        "steps": 8, "cfg": 1.0, "sampler": "res_multistep", "scheduler": "simple", "shift": None,
        "resolutions": ("480p",),
        "eta": "5 秒的视频约 2 分钟", "load": "先加载约 42GB 的模型，5 秒的视频约 3 分钟",
    },
    "h3-eros-full": {
        "label": "10Eros-Max H3 · 20 步", "short": "10Eros 20 步",
        "note": "10Eros-Max H3（hybrid beta5 INT8），不挂加速 LoRA，跑 20 步",
        "kind": "h3", "unet": H3_10EROS, "lora": None, "fps": 24, "multiple": 32,
        "steps": 20, "cfg": 1.0, "sampler": "res_multistep", "scheduler": "simple", "shift": None,
        "resolutions": ("480p",),
        "eta": "5 秒的视频约 3 分钟", "load": "先加载约 40GB 的模型，5 秒的视频约 4 分钟",
    },
}
FETCH = {  # 文件名 → fetch_model.py 的参数（仓库、仓库里的路径、ComfyUI\models 下的目录）
    MODELS["mega"]["ckpt"]: f"Phr00t/WAN2.2-14B-Rapid-AllInOne Mega-v12/{MODELS['mega']['ckpt']} checkpoints",
    HIGH: f"{WAN22_REPO} split_files/diffusion_models/{HIGH} diffusion_models",
    LOW: f"{WAN22_REPO} split_files/diffusion_models/{LOW} diffusion_models",
    LORA_HIGH: f"{WAN22_REPO} split_files/loras/{LORA_HIGH} loras",
    LORA_LOW: f"{WAN22_REPO} split_files/loras/{LORA_LOW} loras",
    TEXT_ENCODER: f"Comfy-Org/Wan_2.1_ComfyUI_repackaged split_files/text_encoders/{TEXT_ENCODER} text_encoders",
    VAE: f"{WAN22_REPO} split_files/vae/{VAE} vae",
    H3_UNET: f"{H3_REPO} diffusion_models/{H3_UNET} diffusion_models",
    H3_10EROS: f"TenStrip/10Eros-Max {H3_10EROS} diffusion_models",
    H3_TURBO: f"{H3_REPO} loras/{H3_TURBO} loras",
    H3_TEXT_ENCODER: f"{H3_REPO} text_encoders/{H3_TEXT_ENCODER} text_encoders",
    H3_VIDEO_VAE: f"{H3_REPO} vae/{H3_VIDEO_VAE} vae",
    H3_AUDIO_VAE: f"{H3_REPO} vae/{H3_AUDIO_VAE} vae",
}
LOADERS = {"CheckpointLoaderSimple": "ckpt_name", "UNETLoader": "unet_name", "LoraLoaderModelOnly": "lora_name",
           "CLIPLoader": "clip_name", "VAELoader": "vae_name"}   # 加载模型文件的节点 → 文件名参数


def check_prompt(text):
    """图生视频动的是照片里的人：拦截涉及未成年人的描述；成人 NSFW 校验已按需注释。"""
    # if common.PHOTO_PROMPT.search(text):
    #     raise cs.SwapError("这个描述涉及裸露、脱衣、透视、内衣或性暗示。图生视频动的是照片里的人，不处理这类请求")
    if common.MINOR_PROMPT.search(text):
        raise cs.SwapError("不处理涉及未成年人的描述，请改一下")


# ---------- 模型文件 ----------

def required(m):
    """一个模型要用到的全部文件：[(加载节点, 参数名, 文件名)]。"""
    if m.get("kind") == "h3":   # 主模型（+ 加速 LoRA）、文本编码器、视频 VAE、声音 VAE
        files = [("UNETLoader", "unet_name", m["unet"])]
        files += [("LoraLoaderModelOnly", "lora_name", m["lora"])] if m["lora"] else []
        return files + [("CLIPLoader", "clip_name", H3_TEXT_ENCODER), ("VAELoader", "vae_name", H3_VIDEO_VAE),
                        ("VAELoader", "vae_name", H3_AUDIO_VAE)]
    if m.get("ckpt"):   # 一体化 checkpoint：模型、文本编码器、VAE 都在这一个文件里
        return [("CheckpointLoaderSimple", "ckpt_name", m["ckpt"])]
    files = [("UNETLoader", "unet_name", name) for name in m["unets"]]
    files += [("LoraLoaderModelOnly", "lora_name", name) for name in m["loras"] or ()]
    return files + [("CLIPLoader", "clip_name", TEXT_ENCODER), ("VAELoader", "vae_name", VAE)]


def missing_files(m, lists=None):
    """缺哪些文件。ComfyUI 每次都会重新列模型目录，所以下载完不用重启。lists 让几个模型共用查到的文件列表。"""
    lists = {} if lists is None else lists
    missing = []
    for node_type, field, name in required(m):
        if (node_type, field) not in lists:
            lists[node_type, field] = cs.combo_options(cs.api(f"/object_info/{node_type}", timeout=120),
                                                       node_type, field)
        if name not in lists[node_type, field]:
            missing.append(name)
    return missing


def download_hint(missing):
    return "缺少模型文件，在项目目录下运行：\n" + "\n".join(
        f"  .venv\\Scripts\\python.exe fetch_model.py {FETCH[name]}" for name in missing)


def model_files(nodes):
    """一个工作流加载了哪些模型文件。"""
    return {v["inputs"].get(LOADERS[v["class_type"]]) for v in nodes.values() if v.get("class_type") in LOADERS}


def make_room(m):
    """ComfyUI 上一个跑完的任务用的不是这套模型文件时，先请它卸掉所有模型、清空节点缓存，返回 True（要重新加载）。
    这样内存和显存里不会同时留着两套大模型（Mega 23GB；官方版两个 13GB 加 umt5 6GB，合起来约 56GB）。
    换装、视频换装的模型也一起腾出去：视频换装实测过，SAM3 留在显存里会让 Wan 采样挤满 16GB 显存，慢到像卡死。"""
    last = next(iter(cs.api("/history?max_items=1").values()), None)
    if last and model_files(last["prompt"][2]) == {name for _, _, name in required(m)}:
        return False
    req = urllib.request.Request(cs.SERVER + "/free", data=b'{"unload_models": true, "free_memory": true}',
                                 headers={"Content-Type": "application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=60):
        pass
    time.sleep(2)   # ComfyUI 空闲时才处理这个请求，等它处理完再提交任务
    return True


# ---------- 工作流 ----------

def settings(model, prompt, **overrides):
    """生成用的参数：模型的默认设置，overrides 里不是 None 的项覆盖它。"""
    m = MODELS[model]
    s = dict(model=model, prompt=prompt, negative=m.get("negative", ""), steps=m["steps"], cfg=m["cfg"],
             sampler=m["sampler"], scheduler=m["scheduler"], shift=m["shift"])
    s.update({k: v for k, v in overrides.items() if v is not None})
    return SimpleNamespace(**s)


def work_size(width, height, area, multiple=16):
    """保持原图比例、面积约等于 area，宽高取 multiple 的倍数（Wan 要 16 的倍数，H3 要 32 的倍数）。"""
    scale = math.sqrt(area / (width * height))
    return (max(multiple, int(width * scale) // multiple * multiple),
            max(multiple, int(height * scale) // multiple * multiple))


def fps(m):
    """这个模型的帧率：Wan 是 16 帧/秒，H3 是 24 帧/秒。"""
    return m.get("fps", FPS)


def frame_count(seconds, m=None):
    """Wan 的 VAE 每 4 帧压成 1 帧，所以帧数必须是 4n+1：5 秒 = 81 帧。
    H3 按 17 帧一块处理，帧数要是 17k+5（24 帧/秒，向上取整，和官方模板的算法一样）：5 秒 = 124 帧。"""
    if m and m.get("kind") == "h3":
        n = max(5, round(seconds * fps(m)))
        return n + (5 - n % 17) % 17
    return round(seconds * FPS / 4) * 4 + 1


def vace_nodes(n, m, image, a, width, height, length, seed):
    """Mega：一个 checkpoint，用 VACE 的方式给第 0 帧。返回 (latent, vae) 两个连线。"""
    cs.node(n, "1", "CheckpointLoaderSimple", "加载 Mega v12（模型 + umt5 + VAE）", ckpt_name=m["ckpt"])
    cs.node(n, "2", "ModelSamplingSD3", "采样偏移 shift", model=["1", 0], shift=a.shift)
    cs.node(n, "3", "CLIPTextEncode", "描述：谁、做什么动作、镜头怎么动", clip=["1", 1], text=a.prompt)
    cs.node(n, "4", "CLIPTextEncode", "反向描述（cfg 1 时不起作用）", clip=["1", 1], text=a.negative)
    cs.node(n, "5", "LoadImage", "起始帧", image=image)
    cs.node(n, "6", "SolidMask", "起始帧蒙版：0 = 保持不变", value=0.0, width=width, height=height)
    # 控制视频和蒙版都只有 1 帧：不够 length 的部分由 WanVaceToVideo 补成灰色（0.5）和 1（生成）
    cs.node(n, "7", "WanVaceToVideo", "VACE：第 0 帧给定，后面的帧生成", positive=["3", 0], negative=["4", 0],
            vae=["1", 2], width=width, height=height, length=length, batch_size=1, strength=1.0,
            control_video=["5", 0], control_masks=["6", 0])
    cs.node(n, "8", "KSampler", "采样", model=["2", 0], positive=["7", 0], negative=["7", 1], latent_image=["7", 2],
            seed=seed, steps=a.steps, cfg=a.cfg, sampler_name=a.sampler, scheduler=a.scheduler, denoise=1.0)
    return ["8", 0], ["1", 2]


def moe_nodes(n, m, image, a, width, height, length, seed):
    """官方 Wan2.2 I2V：高噪、低噪两个模型按步数接力（两个 KSamplerAdvanced）。返回 (latent, vae) 两个连线。
    节点编号尽量和 Mega 的对上（2 shift、3/4 描述、5 起始帧、7 条件、8 第一个采样器），多出来的从 12 往后排。"""
    split = a.steps // 2   # 官方模板：20 步时第 10 步交接，打开 4 步 LoRA 时第 2 步
    cs.node(n, "1", "UNETLoader", "高噪模型：前半段，定构图和动作", unet_name=m["unets"][0], weight_dtype="default")
    cs.node(n, "12", "UNETLoader", "低噪模型：后半段，补细节", unet_name=m["unets"][1], weight_dtype="default")
    high, low = ["1", 0], ["12", 0]
    if m["loras"]:
        cs.node(n, "13", "LoraLoaderModelOnly", "4 步加速 LoRA（高噪）", model=high, lora_name=m["loras"][0],
                strength_model=1.0)
        cs.node(n, "14", "LoraLoaderModelOnly", "4 步加速 LoRA（低噪）", model=low, lora_name=m["loras"][1],
                strength_model=1.0)
        high, low = ["13", 0], ["14", 0]
    cs.node(n, "2", "ModelSamplingSD3", "采样偏移 shift（高噪）", model=high, shift=a.shift)
    cs.node(n, "15", "ModelSamplingSD3", "采样偏移 shift（低噪）", model=low, shift=a.shift)
    cs.node(n, "16", "CLIPLoader", "文本编码器 umt5", clip_name=TEXT_ENCODER, type="wan", device="default")
    cs.node(n, "17", "VAELoader", "Wan VAE", vae_name=VAE)
    cs.node(n, "3", "CLIPTextEncode", "描述：谁、做什么动作、镜头怎么动", clip=["16", 0], text=a.prompt)
    cs.node(n, "4", "CLIPTextEncode", "反向描述（cfg 1 时不起作用）", clip=["16", 0], text=a.negative)
    cs.node(n, "5", "LoadImage", "起始帧", image=image)
    # 起始帧按目标尺寸居中裁剪、缩放后和 length-1 帧灰色一起编码，作为条件拼进模型输入；蒙版标出第 0 帧是给定的
    cs.node(n, "7", "WanImageToVideo", "起始帧编码进条件，后面的帧由模型生成", positive=["3", 0], negative=["4", 0],
            vae=["17", 0], width=width, height=height, length=length, batch_size=1, start_image=["5", 0])
    shared = dict(positive=["7", 0], negative=["7", 1], noise_seed=seed, steps=a.steps, cfg=a.cfg,
                  sampler_name=a.sampler, scheduler=a.scheduler)
    cs.node(n, "8", "KSamplerAdvanced", f"高噪模型：第 0–{split} 步", model=["2", 0], latent_image=["7", 2],
            add_noise="enable", start_at_step=0, end_at_step=split, return_with_leftover_noise="enable", **shared)
    cs.node(n, "18", "KSamplerAdvanced", f"低噪模型：第 {split}–{a.steps} 步", model=["15", 0], latent_image=["8", 0],
            add_noise="disable", start_at_step=split, end_at_step=10000, return_with_leftover_noise="disable",
            **shared)
    return ["18", 0], ["17", 0]


def h3_nodes(n, m, image, a, width, height, length, seed):
    """MiniMax H3：和官方模板 video_minimax_h3_i2v 一样的节点。返回 (latent, 视频 VAE, 声音) 三个连线。
    节点编号和另外两种对上（1 模型、5 起始帧、7 条件、8 采样），多出来的从 12 往后排；9、10、11 留给 build_nodes()。"""
    cs.node(n, "1", "UNETLoader", "MiniMax H3 主模型（画面 + 声音）", unet_name=m["unet"], weight_dtype="default")
    model = ["1", 0]
    if m["lora"]:
        cs.node(n, "12", "LoraLoaderModelOnly", "8 步加速 LoRA", model=model, lora_name=m["lora"], strength_model=1.0)
        model = ["12", 0]
    cs.node(n, "13", "CLIPLoader", "文本编码器 Qwen3-VL 32B", clip_name=H3_TEXT_ENCODER, type="minimax", device="default")
    cs.node(n, "14", "VAELoader", "视频 VAE", vae_name=H3_VIDEO_VAE)
    cs.node(n, "15", "VAELoader", "声音 VAE", vae_name=H3_AUDIO_VAE)
    cs.node(n, "5", "LoadImage", "起始帧", image=image)
    # 起始帧和描述一起编码成条件；输出的 latent 里画面和声音在一起，采样后分别用两个 VAE 解码
    cs.node(n, "7", "MiniMaxH3ImageToVideo", "起始帧 + 描述（画面、动作、声音）", clip=["13", 0], vae=["14", 0],
            prompt=a.prompt, width=width, height=height, length=length, first_frame=["5", 0])
    cs.node(n, "16", "RandomNoise", "随机噪声", noise_seed=seed)
    cs.node(n, "17", "BasicGuider", "引导（没有 cfg，模板就是这样）", model=model, conditioning=["7", 0])
    cs.node(n, "18", "KSamplerSelect", "采样器", sampler_name=a.sampler)
    cs.node(n, "19", "BasicScheduler", "步数", model=model, scheduler=a.scheduler, steps=a.steps, denoise=1.0)
    cs.node(n, "8", "SamplerCustomAdvanced", "采样", noise=["16", 0], guider=["17", 0], sampler=["18", 0],
            sigmas=["19", 0], latent_image=["7", 1])
    cs.node(n, "20", "VAEDecodeAudio", "解码声音", samples=["8", 0], vae=["15", 0])
    return ["8", 0], ["14", 0], ["20", 0]


def build_nodes(image, a, width, height, length, seed):
    """a 来自 settings()：model、prompt、negative、steps、cfg、sampler、scheduler、shift。"""
    m = MODELS[a.model]
    n = {}
    audio = None
    if m.get("kind") == "h3":
        samples, vae, audio = h3_nodes(n, m, image, a, width, height, length, seed)
    else:
        samples, vae = (vace_nodes if m.get("ckpt") else moe_nodes)(n, m, image, a, width, height, length, seed)
    cs.node(n, "9", "VAEDecode", "解码", samples=samples, vae=vae)
    cs.node(n, "10", "CreateVideo", f"合成视频（{fps(m)} 帧/秒）", images=["9", 0], fps=fps(m),
            **({"audio": audio} if audio else {}))
    cs.node(n, SAVE, "SaveVideo", "保存 mp4", video=["10", 0], filename_prefix="i2v/i2v", **MP4)
    return n


def frame_sheet(image_path, video_path, width, height, dest, count=6, tile_h=384, rate=FPS):
    """原图（按同样方式居中裁剪）加上均匀抽出的 count 帧拼成一行，一眼看出动作和人物有没有走样。"""
    import av
    with Image.open(image_path) as im:
        first = ImageOps.fit(ImageOps.exif_transpose(im).convert("RGB"), (width, height))
    with av.open(str(video_path)) as c:
        frames = [f.to_image() for f in c.decode(video=0)]
    picks = [round(i * (len(frames) - 1) / (count - 1)) for i in range(count)]
    tiles = [first] + [frames[i] for i in picks]
    labels = ["input"] + [f"{i / rate:.1f}s" for i in picks]
    tw, gap = round(tile_h * width / height), 8
    sheet = Image.new("RGB", (tw * len(tiles) + gap * (len(tiles) - 1), tile_h), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=22)
    for k, (tile, label) in enumerate(zip(tiles, labels)):
        x = k * (tw + gap)
        sheet.paste(tile.resize((tw, tile_h), Image.LANCZOS), (x, 0))
        draw.text((x + 8, 6), label, fill="white", font=font, stroke_width=2, stroke_fill="black")
    sheet.save(dest, quality=90)


def main():
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", help="起始帧图片")
    ap.add_argument("--prompt", required=True, help="英文描述：谁、做什么动作、镜头怎么动")
    ap.add_argument("--model", choices=MODELS, default=next(iter(MODELS)),
                    help="wan22（默认：官方 + 4 步 LoRA）、mega（社区合并版）、wan22-full（官方原版 20 步，很慢）、"
                         "h3（MiniMax H3 官方 + 8 步 LoRA，带声音）、h3-full（H3 原版 20 步）、"
                         "h3-eros（10Eros-Max + 8 步 LoRA）或 h3-eros-full（10Eros-Max 20 步）")
    ap.add_argument("--negative", help="反向描述；cfg 1 时不起作用。wan22-full 默认用官方模板那句")
    ap.add_argument("--seconds", type=float, default=5, help="视频长度，1-5 秒，默认 5")
    ap.add_argument("--size", choices=AREAS, default="480p", help="480p（默认）；mega 还可以选 720p（慢很多）")
    ap.add_argument("--seed", type=int, help="不填则随机")
    ap.add_argument("--steps", type=int, help="采样步数，默认用模型的设置（mega、wan22 是 4 步，h3 / h3-eros 8 步，"
                                              "wan22-full、h3-full、h3-eros-full 20 步）")
    ap.add_argument("--sampler", help="默认用模型的设置（mega：dpmpp_sde，wan22：euler，h3：res_multistep）")
    ap.add_argument("--scheduler", help="默认用模型的设置（mega：beta，wan22、h3：simple）")
    ap.add_argument("--shift", type=float, help="采样偏移，默认用模型的设置（mega：8，wan22：5；h3 不用）")
    ap.add_argument("--out", help="结果保存目录，默认 outputs\\i2v")
    ap.add_argument("--export-workflow", metavar="PATH", help="另存 PATH_api.json（API 格式工作流）")
    a = ap.parse_args()
    m = MODELS[a.model]
    path = Path(a.image)
    if not path.is_file():
        ap.error(f"找不到图片：{path}")
    if not 1 <= a.seconds <= 5:
        ap.error("--seconds 要在 1 到 5 之间")
    if a.size not in m["resolutions"]:
        ap.error(f"{a.model} 只支持 {'、'.join(m['resolutions'])}")
    if a.steps is not None and a.steps < 2:
        ap.error("--steps 至少 2")
    opts = settings(a.model, a.prompt, negative=a.negative, steps=a.steps, sampler=a.sampler,
                    scheduler=a.scheduler, shift=a.shift)

    proc = None
    try:
        #check_prompt(a.prompt)
        with Image.open(path) as im:
            width, height = work_size(*ImageOps.exif_transpose(im).size, AREAS[a.size], m.get("multiple", 16))
        length = frame_count(a.seconds, m)
        seed = a.seed if a.seed is not None else random.randrange(2**32)
        out_dir = Path(a.out) if a.out else cs.ROOT / "outputs" / "i2v"
        out_dir.mkdir(parents=True, exist_ok=True)

        proc = None if cs.server_up() else cs.start_server()
        missing = missing_files(m)
        if missing:
            raise cs.SwapError(download_hint(missing))
        print(f"{path.name}  {m['label']}  {width}x{height}  {length} 帧（{(length - 1) / fps(m):g} 秒）  "
              f"{opts.steps} 步  seed={seed}", flush=True)
        if make_room(m) and not proc:
            print("    已请 ComfyUI 先卸掉上一个任务的模型，这次要重新加载", flush=True)
        nodes = build_nodes(cs.upload_image(path), opts, width, height, length, seed)
        if a.export_workflow:
            dest = Path(a.export_workflow)
            dest = dest.with_name(dest.name + "_api.json")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(nodes, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"    已导出工作流：{dest}")
        outputs = cs.run(nodes, "图生视频")
        name = f"{path.stem}_{a.model}_{cs.slug(a.prompt)}_{seed}"
        video = out_dir / f"{name}.mp4"
        cs.fetch_output(outputs[SAVE]["images"][0], video)
        sheet = out_dir / f"{name}_frames.jpg"
        frame_sheet(path, video, width, height, sheet, rate=fps(m))
        print(f"    已保存：{video}\n    预览图：{sheet}")
    except cs.SwapError as e:
        sys.exit(str(e))
    finally:
        if proc:
            cs.stop_server(proc)


if __name__ == "__main__":
    main()
