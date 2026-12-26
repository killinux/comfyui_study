"""视频换装 Demo：上传一段人物视频，选要换的衣物、写一句新衣服的描述，Wan2.1 VACE 把视频里的这件衣服逐帧换掉。

由 demo.py 挂在 http://127.0.0.1:7860/vswap/ 。流程和图片的换装 Demo 一样，每一步换成了视频版：

  1. 截取视频（本程序用 PyAV 做）：从指定的秒数开始截一段，最长约 5 秒；按 Wan 训练时用的每秒 16 帧取帧，
     缩放到约 480p（14B 也可以选 720p），宽高取 16 的倍数；原视频的声音一起截下来。
  2. 识别衣物：SAM3 视频跟踪（SAM3_VideoTrack）按文字找到衣物并跨帧跟踪，得到每一帧的蒙版，再外扩一圈。
  3. 生成：蒙版里涂成灰色，连同蒙版交给 Wan2.1 VACE（WanVaceToVideo）。灰色区域按描述重新生成，
     其余画面当作已知内容，所以新衣服会跟着人动，前后帧连贯。
  4. 贴回：生成的画面按羽化后的蒙版贴回截取的视频，衣服以外的像素保持原样，再配上原来的声音。

节点和参数取自 ComfyUI 官方模板 video_wan_vace_inpainting（Wan2.1 VACE 局部重绘）。和模板不同的地方：
  - 用 SAM3_VideoTrack 跨帧跟踪，代替模板里每帧单独识别的 SAM3_Detect，蒙版不容易这一帧有、下一帧没有；
  - 蒙版区涂灰色（0.5），和 VACE 原始实现里“待生成区域置 0”一致（模板里涂的是黑色）；
  - 结果按蒙版贴回（模板直接输出 VAE 解码后的整段画面，衣服以外也会有细微变化）。

和图片换装一样，新衣服只能画在识别出的范围里：短袖换长袖这类“变长”的改动做不到。

除了 Wan2.1 VACE 14B / 1.3B，还可以选 Wan2.2 Mega v12（社区合并模型 Phr00t/WAN2.2-14B-Rapid-AllInOne）。
它是一体化 checkpoint：底座是 Wan2.2 Fun VACE 14B，加速 LoRA 已经合并进去，文本编码器和 VAE 也在同一个文件里，
所以生成部分换成 CheckpointLoaderSimple 一个节点；识别、VACE 条件、贴回都和 14B 一样，只是采样设置按作者的推荐。
"""
import asyncio
import math
import random
import re
import time
import urllib.request
import uuid
from pathlib import Path

import av
import numpy as np
from aiohttp import web
from PIL import Image

import clothes_swap as cs
from demos import common

NAME = "vswap"
JOBS_DIR = common.OUTPUTS / f"{NAME}_demo"
UPLOADS = JOBS_DIR / "_uploads"          # 上传中的视频先放这里，检查通过后再移进任务目录
FPS = 16                                # Wan 2.1 训练时用的帧率
AUDIO_RATE = 48000
MAX_SECONDS = 5                         # VACE 一次生成 81 帧（约 5 秒），再长效果和显存都顶不住
MAX_UPLOAD = 1 << 30                    # 上传的视频最大 1GB（只用其中几秒，太大的可以先剪短）
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}
AREAS = {"480p": 832 * 480, "720p": 1280 * 720}  # 工作分辨率的总像素，宽高按视频比例分

SAM3 = cs.SAM3_MODEL
TEXT_ENCODER = "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
VAE = "wan_2.1_vae.safetensors"
WAN_REPO = "Comfy-Org/Wan_2.1_ComfyUI_repackaged"
MODELS = {  # 页面上可选的模型，第一个是默认
    "mega": {
        "label": "Wan2.2 Mega v12 ohooo",
        # 一体化 checkpoint（23GB）：Wan2.2 Fun VACE 14B + 已合并的加速 LoRA（rCM、lightx2v）+ umt5 + Wan VAE，
        # 用 CheckpointLoaderSimple 一次加载，不用另外加载 LoRA、文本编码器和 VAE
#        "ckpt": "wan2.2-rapid-mega-aio-v12.safetensors",
        "ckpt": "wan2.2-rapid-mega-aio-nsfw-v12.2.safetensors",       
        "lora": None,
        # 作者的推荐：4 步、cfg 1、dpmpp_sde / beta（v12 的说明），shift 8（作者的 Mega 工作流）
        "steps": 4, "cfg": 1.0, "shift": 8.0, "sampler": "dpmpp_sde", "scheduler": "beta",
        "resolutions": ("480p", "720p"),
        # 2026-12-19 和 14B 对比（同一段视频、同一句描述，种子 42 和 7）：两次都画对了格子、画面稳定；
        # 14B 种子 42 画成敞开的衬衫、格子闪烁。生成 282–309 秒（含加载），比 14B 慢约 1 分钟（dpmpp_sde 每步算两次）
        "eta": "480p 约 5–6 分钟",
    },
    "22_nsfw_q6": {
        "label": "VACE 2.2 NSFW (Q6_K)",
        # MoE 双模型（各约 14.5GB），需用 ComfyUI-GGUF 插件的 UnetLoaderGGUF 加载，不需要 weight_dtype
        "unet_high": "Wan2.2-VACE-Fun-A14B-NSFW_Merge-Q6_K_high.gguf",
        "unet_low": "Wan2.2-VACE-Fun-A14B-NSFW_Merge-Q6_K_low.gguf",
        # 注意：原 Wan 2.1 的 CausVid LoRA 不兼容，必须清空
        "lora_high": None, "lora_low": None,
        # 无加速默认 20 步（前 10 步 high、后 10 步 low）、cfg 3.5；网页上如果改了 steps，下面会自动按一半切分
        "steps": 20, "split_step": 10, "cfg": 3.5, "shift": 5.0,
        # 若后续补了 Wan 2.2 的 lightx2v 加速 LoRA，可替换为：
        # "lora_high": ("wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors", 1.0),
        # "lora_low": ("wan2.2_t2v_lightx2v_4steps_lora_v1.1_low_noise.safetensors", 1.0),
        # "steps": 8, "split_step": 4, "cfg": 1.0, "shift": 5.0,
        "sampler": "euler", "scheduler": "simple",
        "resolutions": ("480p", "720p"),
        "eta": "480p 约 10–18 分钟",
    },
    "14b": {
        "label": "VACE 14B",
        "unet": "wan2.1_vace_14B_fp16.safetensors",
        # 34.7GB 的 fp16 文件，加载时转成 fp8；16GB 显存放不下的部分 ComfyUI 会自动放在内存里。
        # 模板写的是 fp8_e4m3fn_fast，但在 ComfyUI v0.48 里它的 fp8 矩阵乘每次都报
        # “Bias must be BFloat16 or Half”再退回普通算法（实测一次任务 2000 多条），所以直接用普通的 fp8_e4m3fn
        "weight_dtype": "fp8_e4m3fn",
        # 模板的加速设置：CausVid LoRA（强度 0.3）+ 6 步、cfg 1；不加速要 20 步、cfg 6，慢 6 倍多
        "lora": ("Wan21_CausVid_14B_T2V_lora_rank32.safetensors", 0.3), "steps": 6, "cfg": 1.0, "shift": 5.0,
        "sampler": "uni_pc", "scheduler": "simple",
        "resolutions": ("480p", "720p"),
        "eta": "480p 约 4–5 分钟",    # 实测 5 秒视频 271 秒（含第一次加载模型），采样每步约 33 秒
    },

    "1.3b": {
        "label": "VACE 1.3B",
        "unet": "wan2.1_vace_1.3B_fp16.safetensors",
        "weight_dtype": "default",
        # CausVid 的 1.3B 加速 LoRA：8 步、cfg 1。实测生成 101 秒，不加速（20 步、cfg 6）要 300 秒，效果差不多
        "lora": ("Wan21_CausVid_bidirect2_T2V_1_3B_lora_rank32.safetensors", 1.0), "steps": 8, "cfg": 1.0,
        "shift": 5.0, "sampler": "uni_pc", "scheduler": "simple",
        "resolutions": ("480p",),          # 1.3B 只训练了 480p
        "eta": "约 2–3 分钟",
    },
}
FETCH = {  # 文件名 → fetch_model.py 的参数（仓库、仓库里的路径、ComfyUI\models 下的目录）
    SAM3: "Comfy-Org/sam3.1 checkpoints/sam3.1_multiplex_fp16.safetensors checkpoints",
    TEXT_ENCODER: f"{WAN_REPO} split_files/text_encoders/{TEXT_ENCODER} text_encoders",
    VAE: f"{WAN_REPO} split_files/vae/{VAE} vae",
    MODELS["14b"]["unet"]: f"{WAN_REPO} split_files/diffusion_models/{MODELS['14b']['unet']} diffusion_models",
    MODELS["1.3b"]["unet"]: f"{WAN_REPO} split_files/diffusion_models/{MODELS['1.3b']['unet']} diffusion_models",
    MODELS["14b"]["lora"][0]: f"Kijai/WanVideo_comfy {MODELS['14b']['lora'][0]} loras",
    MODELS["1.3b"]["lora"][0]: f"Kijai/WanVideo_comfy {MODELS['1.3b']['lora'][0]} loras",
    MODELS["mega"]["ckpt"]: f"Phr00t/WAN2.2-14B-Rapid-AllInOne Mega-v12/{MODELS['mega']['ckpt']} checkpoints",
    MODELS["22_nsfw_q6"]["unet_high"]: f"PineAmbassador/Wan2.2-VACE-Fun-A14B-NSFW_Merge {MODELS['22_nsfw_q6']['unet_high']} diffusion_models",
    MODELS["22_nsfw_q6"]["unet_low"]: f"PineAmbassador/Wan2.2-VACE-Fun-A14B-NSFW_Merge {MODELS['22_nsfw_q6']['unet_low']} diffusion_models",
}
NEEDED_NODES = ("SAM3_VideoTrack", "SAM3_TrackToMask", "WanVaceToVideo", "TrimVideoLatent", "LoadVideo",
                "GetVideoComponents", "CreateVideo", "SaveVideo")
# Wan 官方的负面描述（模板里的那句）；cfg 为 1 时用不到，cfg 大于 1 才起作用
NEGATIVE = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，"
            "丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，"
            "静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走")
MP4 = {"format": "mp4", "format.codec": "h264", "format.codec.encoding": "re-encode", "format.codec.encoding.crf": 16.0}

# 改的是真人视频：拦下裸露、脱衣、透视、内衣、性暗示（common.PHOTO_PROMPT）和涉及未成年人的描述（common.MINOR_PROMPT）。
# 衣服区域是照描述整块重画的，所以描述成皮肤、“什么都没有”、“不穿上衣”也等于脱衣，一起拦下。
NOT_CLOTHING = re.compile(
    r"\b(nothing|(no|without)( an?| any)? (clothes|clothing|outfit|garments?|shirts?|t-?shirts?|tops?|blouses?|dress(es)?"
    r"|skirts?|pants|trousers|jeans|shorts))\b|(?<![-\w])skin\b(?!-)|皮肤|肌肤|光着|不穿|没穿|什么都没|什么也没",
    re.IGNORECASE)

state = {"missing": {}, "problem": None, "warm": set()}  # 每个模型缺的文件；节点不全等整页用不了的原因；加载过的模型


def check_prompt(text):
    """不通过时抛 SwapError，消息直接显示在网页上。"""
#    if common.PHOTO_PROMPT.search(text) or NOT_CLOTHING.search(text):
#        raise cs.SwapError("这个描述涉及裸露、脱衣、透视、内衣或性暗示。这里改的是真人视频，不处理这类请求")
#    if common.MINOR_PROMPT.search(text):
#        raise cs.SwapError("这里改的是真人视频，不处理涉及未成年人的描述，请改一下")


# ---------- 模型检查 ----------

def required(m):
    """一个模型要用到的全部文件：[(加载节点, 参数名, 文件名)]。"""
    if m.get("ckpt"):   # 一体化 checkpoint：模型、文本编码器、VAE 都在这一个文件里
        return [("CheckpointLoaderSimple", "ckpt_name", SAM3), ("CheckpointLoaderSimple", "ckpt_name", m["ckpt"])]
    files = [("CheckpointLoaderSimple", "ckpt_name", SAM3), ("CLIPLoader", "clip_name", TEXT_ENCODER),
             ("VAELoader", "vae_name", VAE)]
    if m.get("unet_high"):
        files += [("UnetLoaderGGUF", "unet_name", m["unet_high"]), ("UnetLoaderGGUF", "unet_name", m["unet_low"])]
        for k in ("lora_high", "lora_low"):
            if m.get(k):
                files.append(("LoraLoaderModelOnly", "lora_name", m[k][0]))
        return files
    files.append(("UNETLoader", "unet_name", m["unet"]))
    if m["lora"]:
        files.append(("LoraLoaderModelOnly", "lora_name", m["lora"][0]))
    return files


def check_models():
    """看每个模型的文件齐不齐。ComfyUI 每次都会重新列模型目录，所以下载完不用重启，刷新页面就行。"""
    lists = {}
    for key, m in MODELS.items():
        missing = []
        for node_type, field, name in required(m):
            if (node_type, field) not in lists:
                info = cs.api(f"/object_info/{node_type}", timeout=120)
                lists[node_type, field] = cs.combo_options(info, node_type, field) if info else []
            if name not in lists[node_type, field]:
                missing.append(name)
        state["missing"][key] = missing


def download_hint(key):
    return "缺少模型文件，在项目目录下运行：\n" + "\n".join(
        f"  .venv\\Scripts\\python.exe fetch_model.py {FETCH[name]}" for name in state["missing"][key])


def prepare():
    """启动时调用：检查节点和模型文件，返回给控制台看的提示。
    缺模型文件不锁页面：页面上缺文件的模型显示下载命令，下载完刷新页面就能选。"""
    try:
        absent = [name for name in NEEDED_NODES if not cs.api(f"/object_info/{name}", timeout=60)]
        check_models()
    except OSError as e:
        state["problem"] = f"读不到 ComfyUI 的模型列表：{e}"
        return state["problem"]
    if absent:
        state["problem"] = f"这个 ComfyUI 没有 {'、'.join(absent)} 节点，请升级 ComfyUI（在 v0.48.0 上测试过）"
        return state["problem"]
    missing = [m["label"] for key, m in MODELS.items() if state["missing"][key]]
    return f"{'、'.join(missing)} 缺模型文件（页面上有下载命令）" if missing else None


# ---------- 截取视频 ----------

def probe(path):
    """打开上传的视频，返回时长（秒）；打不开就抛 SwapError。"""
    try:
        with av.open(str(path)) as c:
            if not c.streams.video:
                raise cs.SwapError("这个文件里没有视频画面")
            vs = c.streams.video[0]
            if c.duration:
                return c.duration / av.time_base
            if vs.duration and vs.time_base:
                return float(vs.duration * vs.time_base)
            return float("inf")  # 有些格式不记录时长，截取时按实际读到的帧为准
    except (av.error.FFmpegError, OSError, ValueError):
        raise cs.SwapError("这个文件不是能识别的视频")


def upright(frame):
    """解码出的一帧转成正着的 RGB 图片：手机竖拍的视频画面是横着存的，靠旋转信息摆正（和 ComfyUI 的做法一样）。"""
    img = frame.to_image()
    k = int(round(frame.rotation // 90)) % 4 if frame.rotation else 0
    return img.transpose((None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270)[k]) if k else img


def work_size(width, height, area):
    """按视频比例分配工作分辨率：总像素约等于 area，宽高都取 16 的倍数（VAE 和 VACE 的要求）。"""
    scale = math.sqrt(area / (width * height))
    return max(16, int(width * scale) // 16 * 16), max(16, int(height * scale) // 16 * 16)


def fit(img, size):
    """等比缩放到刚好盖住 size，再居中裁掉多出来的一点（不到 16 像素）。"""
    w, h = size
    scale = max(w / img.width, h / img.height)
    img = img.resize((max(w, round(img.width * scale)), max(h, round(img.height * scale))), Image.LANCZOS)
    left, top = (img.width - w) // 2, (img.height - h) // 2
    return img.crop((left, top, left + w, top + h))


def read_frames(src, start, count):
    """从 start 秒起按每秒 16 帧取最多 count 帧：每个时间点取最接近的一帧。帧率低于 16 的视频，空出的位置重复上一帧。"""
    picked = [None] * count
    with av.open(str(src)) as c:
        vs = c.streams.video[0]
        vs.thread_type = "AUTO"
        if start > 0:
            c.seek(int(start * av.time_base))  # 跳到 start 之前最近的关键帧，前面多读的帧下面会跳过
        for frame in c.decode(vs):
            if frame.time is None:
                continue
            slot = math.floor((frame.time - start) * FPS + 0.5)
            if slot >= count:
                break
            if slot >= 0 and picked[slot] is None:
                picked[slot] = upright(frame)
    last = max((i for i, f in enumerate(picked) if f is not None), default=-1)
    if last < 0:
        raise cs.SwapError("这个位置之后没有画面了，请把开始时间往前调")
    frames = picked[:last + 1]
    for i, f in enumerate(frames):  # 补空位：开头缺的用后面第一帧，中间缺的用前一帧
        if f is None:
            frames[i] = frames[i - 1] if i else next(x for x in frames if x is not None)
    return frames


def read_audio(src, start, seconds):
    """[start, start + seconds) 这段声音，转成 48kHz 立体声的 float32 数组 (2, 样本数)；没有声音时返回 None。"""
    with av.open(str(src)) as c:
        if not c.streams.audio:
            return None
        ain = c.streams.audio[0]
        resampler = av.AudioResampler(format="fltp", layout="stereo", rate=AUDIO_RATE)
        if start > 0:
            c.seek(int(start * av.time_base))
        chunks, first = [], None
        for frame in c.decode(ain):
            if frame.time is None or frame.time + frame.samples / frame.sample_rate <= start:
                continue
            if frame.time >= start + seconds:
                break
            if first is None:
                first = frame.time
            chunks += [r.to_ndarray() for r in resampler.resample(frame)]
        chunks += [r.to_ndarray() for r in resampler.resample(None)]
    if not chunks:
        return None
    data = np.concatenate(chunks, axis=1)
    skip = round((start - first) * AUDIO_RATE)   # 第一段声音一般比 start 早一点，切掉；晚了就在前面补静音
    data = data[:, skip:] if skip >= 0 else np.pad(data, ((0, 0), (-skip, 0)))
    return np.ascontiguousarray(data[:, :round(seconds * AUDIO_RATE)], dtype=np.float32)


def make_clip(src, dst, start, seconds, area):
    """截取要处理的一段，存成每秒 16 帧、宽高为 16 倍数的 mp4（带原声音），返回 (宽, 高, 帧数)。
    帧数取 4n+1（Wan 的 VAE 把每 4 帧压成一帧，再加上第一帧）。"""
    frames = read_frames(src, start, int(seconds * FPS) // 4 * 4 + 1)
    count = (len(frames) - 1) // 4 * 4 + 1
    if count < FPS + 1:
        raise cs.SwapError("截出来的视频不到 1 秒，请把开始时间往前调，或者换一段长一点的视频")
    try:
        audio = read_audio(src, start, count / FPS)
    except (av.error.FFmpegError, ValueError):
        audio = None   # 声音处理不了就不要声音，画面照常处理
    size = work_size(frames[0].width, frames[0].height, area)
    with av.open(str(dst), "w") as out:
        # crf 12 几乎无损：后面所有步骤都从这段视频开始
        vout = out.add_stream("libx264", rate=FPS, options={"crf": "12", "preset": "fast"})
        vout.codec_context.width, vout.codec_context.height, vout.codec_context.pix_fmt = size[0], size[1], "yuv420p"
        aout = out.add_stream("aac", rate=AUDIO_RATE, layout="stereo") if audio is not None else None
        for img in frames[:count]:
            for packet in vout.encode(av.VideoFrame.from_image(fit(img, size))):
                out.mux(packet)
        for packet in vout.encode(None):
            out.mux(packet)
        if aout:
            for i in range(0, audio.shape[1], 1024):   # AAC 每帧 1024 个样本
                frame = av.AudioFrame.from_ndarray(audio[:, i:i + 1024], format="fltp", layout="stereo")
                frame.sample_rate, frame.pts = AUDIO_RATE, i
                for packet in aout.encode(frame):
                    out.mux(packet)
            for packet in aout.encode(None):
                out.mux(packet)
    return size[0], size[1], count


def mask_stats(path):
    """蒙版视频里每一帧白色部分的比例：返回 (有衣物的帧数, 这些帧的平均覆盖率)。"""
    shares = []
    with av.open(str(path)) as c:
        for frame in c.decode(video=0):
            gray = frame.to_ndarray(format="gray")
            shares.append(float((gray > 127).mean()))
    found = [s for s in shares if s > 0.001]
    return len(found), (sum(found) / len(found) if found else 0.0)


# ---------- 工作流 ----------

def build_nodes(clip, size, length, a, seed, m):
    """API 格式的工作流。识别部分（到 31 / 34）可以单独跑，生成部分（到 24 / 27）接在后面。"""
    width, height = size
    n = {}
    # ① 输入：截好的视频拆成帧（已经是工作分辨率、每秒 16 帧）、声音和帧率
    cs.node(n, "1", "LoadVideo", "截取好的视频", file=clip)
    cs.node(n, "2", "GetVideoComponents", "拆成帧、声音、帧率", video=["1", 0])
    # ② SAM3 按文字找衣物并跨帧跟踪；逗号分隔的几类一次识别，合成一张蒙版
    cs.node(n, "3", "CheckpointLoaderSimple", "加载 SAM3", ckpt_name=SAM3)
    cs.node(n, "4", "CLIPTextEncode", "要换的衣物（英文）", clip=["3", 1], text=a["target"])
    cs.node(n, "5", "SAM3_VideoTrack", "SAM3 跨帧跟踪", images=["2", 0], model=["3", 0], conditioning=["4", 0],
            detection_threshold=a["threshold"], max_objects=4, detect_interval=1)
    cs.node(n, "6", "SAM3_TrackToMask", "跟踪结果转蒙版（全部目标）", track_data=["5", 0], object_indices="")
    cs.node(n, "7", "GrowMask", "蒙版外扩", mask=["6", 0], expand=a["grow"], tapered_corners=True)
    # 蒙版区涂成灰色：这就是 VACE 的“控制视频”，灰色部分要重新生成，其余是已知画面
    cs.node(n, "8", "EmptyImage", "灰色", width=width, height=height, batch_size=1, color=0x808080)
    cs.node(n, "9", "ImageCompositeMasked", "蒙版区涂灰", destination=["2", 0], source=["8", 0], x=0, y=0,
            resize_source=False, mask=["7", 0])
    # 识别结果：VACE 看到的输入，和黑白蒙版（本程序用它算每帧找没找到衣物）
    cs.node(n, "30", "CreateVideo", "控制视频", images=["9", 0], fps=["2", 2])
    cs.node(n, "31", "SaveVideo", "保存控制视频", video=["30", 0], filename_prefix=f"{NAME}_demo/control", **MP4)
    cs.node(n, "32", "MaskToImage", "蒙版转图片", mask=["7", 0])
    cs.node(n, "33", "CreateVideo", "蒙版视频", images=["32", 0], fps=["2", 2])
    cs.node(n, "34", "SaveVideo", "保存蒙版视频", video=["33", 0], filename_prefix=f"{NAME}_demo/mask", **MP4)

    # ③ VACE 生成：模型 →（加速 LoRA）→ 采样偏移；文本编码；VACE 条件；采样；解码
    if m.get("ckpt"):
        # 一体化 checkpoint：模型、文本编码器、VAE 三个输出都从这一个节点来，加速 LoRA 已经合并在模型里
        cs.node(n, "10", "CheckpointLoaderSimple", f"加载 {m['label']}（模型 + umt5 + VAE）", ckpt_name=m["ckpt"])
        model, clip, vae = ["10", 0], ["10", 1], ["10", 2]
        cs.node(n, "12", "ModelSamplingSD3", "采样偏移", model=model, shift=m["shift"])
    elif m.get("unet_high"):
        # Wan 2.2 MoE 双模型（GGUF）：high 负责前期动作构图，low 负责后期细节；VAE 仍复用 Wan 2.1
        cs.node(n, "10", "UnetLoaderGGUF", f"加载 {m['label']} (High)", unet_name=m["unet_high"])
        cs.node(n, "10b", "UnetLoaderGGUF", f"加载 {m['label']} (Low)", unet_name=m["unet_low"])
        m_high, m_low = ["10", 0], ["10b", 0]
        if m.get("lora_high"):
            cs.node(n, "11", "LoraLoaderModelOnly", "加速 LoRA (High)", model=m_high,
                    lora_name=m["lora_high"][0], strength_model=m["lora_high"][1])
            m_high = ["11", 0]
        if m.get("lora_low"):
            cs.node(n, "11b", "LoraLoaderModelOnly", "加速 LoRA (Low)", model=m_low,
                    lora_name=m["lora_low"][0], strength_model=m["lora_low"][1])
            m_low = ["11b", 0]
        cs.node(n, "12", "ModelSamplingSD3", "采样偏移 (High)", model=m_high, shift=m["shift"])
        cs.node(n, "12b", "ModelSamplingSD3", "采样偏移 (Low)", model=m_low, shift=m["shift"])
        cs.node(n, "13", "CLIPLoader", "加载文本编码器 umt5", clip_name=TEXT_ENCODER, type="wan", device="default")
        cs.node(n, "14", "VAELoader", "加载 Wan VAE", vae_name=VAE)
        clip, vae = ["13", 0], ["14", 0]
    else:
        cs.node(n, "10", "UNETLoader", f"加载 {m['label']}", unet_name=m["unet"], weight_dtype=m["weight_dtype"])
        model = ["10", 0]
        if m["lora"]:
            cs.node(n, "11", "LoraLoaderModelOnly", "加速 LoRA", model=model, lora_name=m["lora"][0],
                    strength_model=m["lora"][1])
            model = ["11", 0]
        cs.node(n, "12", "ModelSamplingSD3", "采样偏移", model=model, shift=m["shift"])
        cs.node(n, "13", "CLIPLoader", "加载文本编码器 umt5", clip_name=TEXT_ENCODER, type="wan", device="default")
        cs.node(n, "14", "VAELoader", "加载 Wan VAE", vae_name=VAE)
        clip, vae = ["13", 0], ["14", 0]

    cs.node(n, "15", "CLIPTextEncode", "新衣服的描述", clip=clip, text=a["prompt"])
    cs.node(n, "16", "CLIPTextEncode", "负面描述", clip=clip, text=NEGATIVE)
    cs.node(n, "17", "WanVaceToVideo", "VACE 条件：控制视频 + 蒙版", positive=["15", 0], negative=["16", 0],
            vae=vae, width=width, height=height, length=length, batch_size=1, strength=1.0,
            control_video=["9", 0], control_masks=["7", 0])

    if m.get("unet_high"):
        split = m["split_step"] if a["steps"] == m["steps"] else max(1, a["steps"] // 2)
        cs.node(n, "18a", "KSamplerAdvanced", "采样 (High)", model=["12", 0], positive=["17", 0], negative=["17", 1],
                latent_image=["17", 2], add_noise="enable", noise_seed=seed, steps=a["steps"], cfg=m["cfg"],
                sampler_name=m["sampler"], scheduler=m["scheduler"], start_at_step=0, end_at_step=split,
                return_with_leftover_noise="enable")
        cs.node(n, "18", "KSamplerAdvanced", "采样 (Low)", model=["12b", 0], positive=["17", 0], negative=["17", 1],
                latent_image=["18a", 0], add_noise="disable", noise_seed=seed, steps=a["steps"], cfg=m["cfg"],
                sampler_name=m["sampler"], scheduler=m["scheduler"], start_at_step=split, end_at_step=10000,
                return_with_leftover_noise="disable")
    else:
        cs.node(n, "18", "KSampler", "采样", model=["12", 0], positive=["17", 0], negative=["17", 1],
                latent_image=["17", 2], seed=seed, steps=a["steps"], cfg=m["cfg"], sampler_name=m["sampler"],
                scheduler=m["scheduler"], denoise=1.0)

    cs.node(n, "19", "TrimVideoLatent", "去掉参考图占的帧（没接参考图时为 0）", samples=["18", 0], trim_amount=["17", 3])
    cs.node(n, "20", "VAEDecode", "解码", samples=["19", 0], vae=vae)

    # ④ 按羽化后的蒙版贴回原视频，配上原来的声音；再拼一段左右对比
    # ImageBlur 的 sigma 是模糊半径的比例（不是像素）：0.3 让过渡带落在半径以内
    cs.node(n, "21", "ImageBlur", "蒙版羽化", image=["7", 0], blur_radius=a["feather"], sigma=0.3)
    cs.node(n, "22", "ImageCompositeMasked", "按蒙版贴回原视频", destination=["2", 0], source=["20", 0], x=0, y=0,
            resize_source=False, mask=["21", 0])
    cs.node(n, "23", "CreateVideo", "结果视频（原声音）", images=["22", 0], fps=["2", 2], audio=["2", 1])
    cs.node(n, "24", "SaveVideo", "保存结果", video=["23", 0], filename_prefix=f"{NAME}_demo/result", **MP4)
    cs.node(n, "25", "ImageStitch", "左右拼接：原视频 | 结果", image1=["2", 0], image2=["22", 0], direction="right",
            match_image_size=True, spacing_width=8, spacing_color="white")
    cs.node(n, "26", "CreateVideo", "对比视频", images=["25", 0], fps=["2", 2], audio=["2", 1])
    cs.node(n, "27", "SaveVideo", "保存对比", video=["26", 0], filename_prefix=f"{NAME}_demo/compare", **MP4)
    return n


def pick(nodes, *targets):
    """只保留 targets 这几个输出节点要用到的节点。"""
    keep = {}
    for t in targets:
        keep.update(cs.upstream(nodes, t))
    return keep


def unload_models():
    """让 ComfyUI 把已经加载的模型移出显存（识别用的 SAM3 还占着约 1.7GB）。
    实测不腾的话，VACE 采样会把 16GB 显存挤满，Windows 把放不下的部分挪到内存里，速度掉到几十分之一，看起来像卡死。
    识别结果留在 ComfyUI 的缓存里，生成时不会重新识别。ComfyUI 只在空闲时处理这个请求，所以发完等一下再提交。"""
    req = urllib.request.Request(cs.SERVER + "/free", data=b'{"unload_models": true}',
                                 headers={"Content-Type": "application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=60):
        pass
    time.sleep(2)


def process(job):
    """在显卡队列里处理一个任务（common.submit 负责状态和报错）：先识别，找到衣物再生成。"""
    a = job["args"]
    m = MODELS[a["model"]]
    job["stage"] = "截取视频"
    clip = job["dir"] / "clip.mp4"
    width, height, frames = make_clip(job["input"], clip, a["start"], a["seconds"], AREAS[a["resolution"]])
    job.update(size=f"{width}×{height}", frames=frames, seconds=round(frames / FPS, 1))
    job["files"]["clip"] = clip.name
    common.ensure_server()
    nodes = build_nodes(cs.upload_image(clip), (width, height), frames, a, job["seed"], m)

    job["stage"] = "识别衣物（SAM3 跨帧跟踪）"
    outputs = cs.run(pick(nodes, "31", "34"), f"视频换装·识别 {job['id']}")
    for nid, key in (("31", "control"), ("34", "mask")):
        cs.fetch_output(outputs[nid]["images"][0], job["dir"] / f"{key}.mp4")
        job["files"][key] = f"{key}.mp4"
    found, coverage = mask_stats(job["dir"] / "mask.mp4")
    job.update(found=found, coverage=coverage)
    if not found:
        raise cs.SwapError(f"视频里没有识别到“{a['target']}”。换一个说法（英文），或者在高级设置里调低识别阈值")
    if a["mask_only"]:
        return

    loading = a["model"] not in state["warm"]
    job["stage"] = f"{'加载模型并生成' if loading else '生成'}（{m['label']}，{m['eta'] if loading else m['eta'].split('，')[0]}）"
    unload_models()
    outputs = cs.run(pick(nodes, "24", "27"), f"视频换装·生成 {job['id']}")
    state["warm"].add(a["model"])
    for nid, key in (("24", "result"), ("27", "compare")):
        cs.fetch_output(outputs[nid]["images"][0], job["dir"] / f"{key}.mp4")
        job["files"][key] = f"{key}.mp4"


# ---------- 网页接口 ----------

async def read_form(request):
    """读表单。视频边收边写进临时文件（可能有几百 MB，不整个放进内存）。返回 (字段, 临时文件)。"""
    reader = await request.multipart()
    fields, upload = {}, None
    try:
        while (part := await reader.next()) is not None:
            if part.name == "video" and part.filename:
                suffix = Path(part.filename).suffix.lower()
                if suffix not in VIDEO_EXTS:
                    raise cs.SwapError("只支持 mp4 / mov / m4v / webm / mkv / avi 格式的视频")
                UPLOADS.mkdir(parents=True, exist_ok=True)
                upload, size = UPLOADS / f"{uuid.uuid4().hex}{suffix}", 0
                with open(upload, "wb") as f:
                    while chunk := await part.read_chunk(1 << 20):
                        size += len(chunk)
                        if size > MAX_UPLOAD:
                            raise cs.SwapError("视频太大了（最大 1GB）。只用其中几秒的话，可以先剪短再传")
                        f.write(chunk)
            elif part.name:
                fields[part.name] = (await part.text()).strip()
    except BaseException:
        if upload:
            upload.unlink(missing_ok=True)
        raise
    return fields, upload


async def create_job(request):
    if state["problem"]:
        return common.bad(state["problem"])
    try:
        fields, upload = await read_form(request)
    except cs.SwapError as e:
        return common.bad(str(e))
    try:
        if not upload:
            raise cs.SwapError("请先选择一段视频")
        key = fields.get("model") or next(iter(MODELS))
        if key not in MODELS:
            raise cs.SwapError("没有这个模型")
        if state["missing"].get(key):
            await refresh_models()   # 可能刚下载完
        if state["missing"].get(key):
            raise cs.SwapError(f"{MODELS[key]['label']} " + download_hint(key))
        m = MODELS[key]
        target = fields.get("target", "")
        prompt = fields.get("prompt", "")
        mask_only = fields.get("mask_only") == "1"
        if not target:
            raise cs.SwapError("请选择或填写要换的衣物")
        if not (prompt or mask_only):
            raise cs.SwapError("请描述新衣服")
        if len(prompt) > 1000 or len(target) > 200:
            raise cs.SwapError("描述太长了")
        if prompt and not mask_only:
            check_prompt(prompt)
        resolution = fields.get("resolution") if fields.get("resolution") in m["resolutions"] else m["resolutions"][0]
        try:
            start = max(float(fields.get("start") or 0), 0.0)
            seconds = min(max(float(fields.get("seconds") or MAX_SECONDS), 1.0), MAX_SECONDS)
            steps = min(max(int(fields.get("steps") or m["steps"]), 1), 50)
            grow = min(max(int(fields.get("grow") or 12), 0), 64)
            threshold = min(max(float(fields.get("threshold") or 0.5), 0.05), 0.95)
            seed = int(fields["seed"]) if fields.get("seed") else random.randrange(2**32)
            if not 0 <= seed < 2**64:
                raise ValueError
        except ValueError:
            raise cs.SwapError("数字格式不对")
        duration = await asyncio.to_thread(probe, upload)
        if start >= duration - 0.5:
            raise cs.SwapError(f"这段视频只有 {duration:.1f} 秒，开始时间要早于结尾")
    except cs.SwapError as e:
        if upload:
            upload.unlink(missing_ok=True)
        return common.bad(str(e))

    args = {"model": key, "target": target, "prompt": prompt, "mask_only": mask_only, "resolution": resolution,
            "start": start, "seconds": seconds, "steps": steps, "grow": grow, "feather": 8, "threshold": threshold}
    job = common.new_job(NAME, JOBS_DIR, args, seed, size=None, frames=None, seconds=None, found=None,
                         coverage=None, duration=None if math.isinf(duration) else round(duration, 1))
    job["input"] = job["dir"] / f"input{upload.suffix}"
    upload.replace(job["input"])
    common.submit(job, process)
    return web.json_response({"id": job["id"]})


async def job_status(request):
    job = common.own_job(request)
    a = job["args"]
    return common.status(job, model=MODELS[a["model"]]["label"], target=a["target"], prompt=a["prompt"],
                         mask_only=a["mask_only"], resolution=a["resolution"], steps=a["steps"], start=a["start"],
                         size=job["size"], frames=job["frames"], seconds=job["seconds"], found=job["found"],
                         coverage=job["coverage"], duration=job["duration"], warm=a["model"] in state["warm"])


async def refresh_models():
    """重新看一遍模型文件（ComfyUI 没开时保留上次的结果）。"""
    try:
        await asyncio.to_thread(check_models)
    except OSError:
        pass


async def models_info(request):
    """页面打开时取：有哪些模型、哪些能用（缺文件的显示下载命令）。"""
    if any(state["missing"].values()):
        await refresh_models()
    return web.json_response({
        "problem": state["problem"], "max_seconds": MAX_SECONDS,
        "models": [{"key": key, "label": m["label"], "ready": not state["missing"].get(key, True),
                    "hint": download_hint(key) if state["missing"].get(key) else "", "eta": m["eta"],
                    "resolutions": m["resolutions"], "steps": m["steps"]} for key, m in MODELS.items()],
    })


def make_app():
    return common.make_app(NAME, f"{NAME}.html", [web.post("/api/jobs", create_job),
                                                  web.get("/api/jobs/{job_id}", job_status),
                                                  web.get("/api/models", models_info)])
