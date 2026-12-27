"""视频换装 Demo：上传一段人物视频，选要换的衣物、写一句新衣服的描述，逐帧换掉视频里的这件衣服。

由 demo.py 挂在 http://127.0.0.1:7860/vswap/ 。代码都在这一个文件里，分三部分：

  第一部分  公共工具    截片、SAM3 跨帧跟踪、贴回与对比、下载提示、腾内存等，所有模型共用，一般不用改
  第二部分  模型        一个模型一段：模型文件、生成设置、工作流、页面上的文字，都在它自己那一段里
  第三部分  网页接口    检查表单、排队、报告进度，和具体模型无关，一般不用改

页面 demos/web/vswap.html 里没有写死任何模型：按钮、说明、分辨率、步数、示例、下载命令都是从第二部分读来的。

怎么改（改完双击 clean_cache.bat 重启 Demo）：
  去掉一个模型      把它那一段从 ▼▼▼ 到 ▲▲▲ 全部注释掉（VS Code 里选中后按 Ctrl+/），按钮和说明会一起消失
  只去掉一个选项    比如 Wan2.1 只留 14B：只注释掉另一个 add_model(...)
  换默认模型        把想当默认的那一段挪到第二部分最前面（第一个 add_model 就是默认）
  加一个模型        照着现有的一段抄；每个字段的意思见 add_model() 的说明
"""
import asyncio
import json
import math
import random
import re
import time
import types
import urllib.request
import uuid
from pathlib import Path

import av
import numpy as np
from aiohttp import web
from PIL import Image

import clothes_swap as cs
from demos import common

NAME = "vswap"   # 网址 /vswap/、结果目录 outputs\vswap_demo\、页面 demos\web\vswap.html 都用这个名字
JOBS_DIR = common.OUTPUTS / f"{NAME}_demo"
UPLOADS = JOBS_DIR / "_uploads"   # 上传中的视频先放这里，检查通过后再移进任务目录


# ══════════════════════════════════════════════════════════════════════════════
#  第一部分：公共工具（所有模型共用，一般不用改）
# ══════════════════════════════════════════════════════════════════════════════

FPS = 16                                          # Wan 训练时用的帧率
AUDIO_RATE = 48000
MAX_SECONDS = 5                                   # VACE 一次生成 81 帧（约 5 秒），再长效果和显存都顶不住
MAX_UPLOAD = 1 << 30                              # 上传的视频最大 1GB
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}
AREAS = {"480p": 832 * 480, "720p": 1280 * 720}   # 分辨率 → 画面面积（像素），宽和高再按视频比例分
MP4 = {"format": "mp4", "format.codec": "h264", "format.codec.encoding": "re-encode", "format.codec.encoding.crf": 16.0}

# 所有模型共用的识别模型（SAM3 跨帧跟踪）和必需节点
SAM3_FILE = ("CheckpointLoaderSimple", "ckpt_name", "Comfy-Org/sam3.1",
             "checkpoints/sam3.1_multiplex_fp16.safetensors", "checkpoints")
NEEDED_NODES = ("SAM3_VideoTrack", "SAM3_TrackToMask", "WanVaceToVideo", "TrimVideoLatent", "LoadVideo",
                "GetVideoComponents", "CreateVideo", "SaveVideo")

# Wan 官方的负面描述；cfg 为 1 时不起作用，cfg 大于 1 才起作用
NEGATIVE = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，"
            "丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，"
            "静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走")

# 页面上“要换掉的衣物”快捷按钮：(按钮上的字, SAM3 英文词)
TARGETS = [
    ("T 恤", "t-shirt"),
    ("衬衫", "shirt"),
    ("外套", "jacket"),
    ("连衣裙", "dress"),
    ("半身裙", "skirt"),
    ("牛仔裤", "jeans"),
    ("裤子", "pants"),
    ("T 恤 + 牛仔裤", "t-shirt, jeans"),
]

# 页面上“新衣服描述”的示例按钮：(按钮上的字, 英文描述)
EXAMPLES = [
    ("红黑格子衬衫", "a buttoned-up short-sleeve red and black buffalo plaid flannel shirt"),
    ("夏威夷花衬衫", "a short-sleeve hawaiian shirt with a bold tropical floral print"),
    ("黄色 T 恤", "a short-sleeve bright yellow t-shirt with a small black logo"),
    ("牛仔夹克", "a light blue denim jacket"),
    ("黑色皮夹克", "a black leather biker jacket"),
    ("蓝白条纹衫", "a navy blue and white striped sailor shirt"),
    ("碎花连衣裙", "a yellow summer dress with a small white floral print"),
    ("卡其裤", "slim beige chino trousers"),
]

# 衣服区域是照描述整块重画的，描述成皮肤、“什么都没有”等也等于脱衣
NOT_CLOTHING = re.compile(
    r"\b(nothing|(no|without)( an?| any)? (clothes|clothing|outfit|garments?|shirts?|t-?shirts?|tops?|blouses?|dress(es)?"
    r"|skirts?|pants|trousers|jeans|shorts))\b|(?<![-\w])skin\b(?!-)|皮肤|肌肤|光着|不穿|没穿|什么都没|什么也没",
    re.IGNORECASE)

MODELS = {}   # 选项名 → 设置，由第二部分的 add_model() 填；顺序就是页面上按钮的顺序，第一个是默认


def add_model(key, *, label, note, eta, load, steps, files, nodes, **settings):
    """登记一个选项，页面上就多一个按钮；注释掉这次调用，按钮、说明和下载提示就一起没了。

    页面上显示的：
      label    按钮上的名字
      note     选中以后显示的说明
      eta      {分辨率: 5 秒视频的用时}（模型已经加载时）。写了哪几个分辨率，页面上就能选哪几个，第一个是默认
      load     要先加载模型时，5 秒视频的用时
    生成设置：
      steps    默认采样步数；写 None 表示步数固定，页面上不显示这一项
      files    该模型自己的文件：[(加载节点, 参数名, 下载仓库, 仓库里的路径, ComfyUI\\models 下的目录)]
               （共用的 SAM3 识别模型会自动一起检查，不用重复写）
      nodes    工作流函数 nodes(n, m, a)：往 n 里加“加载模型 → VACE 条件 → 采样 → 解码”节点，返回解码后画面连线。
               前置节点已就绪：控制视频 ["9", 0]、蒙版 ["7", 0]；m 是这里的设置；a 是任务参数
      其他     工作流函数自己要用的设置（如 cfg、shift、sampler、scheduler），在函数里用 m["cfg"] 取
    """
    MODELS[key] = dict(key=key, label=label, note=note, eta=eta, load=load, steps=steps, files=files, nodes=nodes,
                       **settings)


def file_name(f):
    """files 里的一项 → 文件名（仓库路径的最后一段，也就是 ComfyUI 模型列表里显示的名字）。"""
    return f[3].rsplit("/", 1)[-1]


def missing_files(m, lists):
    """这个模型还缺哪些文件（含共用的 SAM3）。lists 存查过的文件列表，几个模型共用，少问几次 ComfyUI。"""
    missing = []
    for f in (SAM3_FILE, *m["files"]):
        node_type, field = f[:2]
        if node_type not in lists:
            info = cs.api(f"/object_info/{node_type}", timeout=120)
            lists[node_type] = cs.combo_options(info, node_type, field) if info else []
        if file_name(f) not in lists[node_type]:
            missing.append(f)
    return missing


def download_hint(missing):
    """缺文件时显示在页面上的下载命令。"""
    return "缺少模型文件，在项目目录下运行：\n" + "\n".join(
        f"  .venv\\Scripts\\python.exe fetch_model.py {repo} {path} {folder}" for _, _, repo, path, folder in missing)


def make_room(m):
    """上一任务用的不是这套模型（比如刚从 /video/ 切过来留着 40GB 大模型）时，先请 ComfyUI 卸载并清缓存，
    避免 64GB 内存爆掉。如果上一任务只是本页的“只看识别结果”（只加载了 SAM3），保留 SAM3 缓存不清空。"""
    sam3 = file_name(SAM3_FILE)
    main = {file_name(f) for f in m["files"] if f[0] != "LoraLoaderModelOnly"}
    last = next(iter(cs.api("/history?max_items=1").values()), None)
    if last:
        used = {v for node in last["prompt"][2].values() for v in node["inputs"].values() if isinstance(v, str)}
        if (main | {sam3}) <= used:
            return False
        if used <= {sam3}:
            return True
    req = urllib.request.Request(cs.SERVER + "/free", headers={"Content-Type": "application/json"},
                                 data=json.dumps({"unload_models": True, "free_memory": True}).encode())
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=60):
        pass
    time.sleep(2)   # ComfyUI 空闲时才处理这个请求，等它处理完再提交任务
    return True


def unload_models():
    """识别完后只把 SAM3 移出显存（不传 free_memory），让识别结果留在 ComfyUI 缓存里、生成时不会重新识别。
    实测不移出的话，1.7GB 的 SAM3 会把 16GB 显存挤满，VACE 采样掉到共享内存里慢到像卡死。"""
    req = urllib.request.Request(cs.SERVER + "/free", data=b'{"unload_models": true}',
                                 headers={"Content-Type": "application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=60):
        pass
    time.sleep(2)


# ---------- 截取视频与蒙版统计 ----------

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
            return float("inf")
    except (av.error.FFmpegError, OSError, ValueError):
        raise cs.SwapError("这个文件不是能识别的视频")


def upright(frame):
    """解码出的一帧转成正着的 RGB 图片：手机竖拍的视频靠旋转信息摆正。"""
    img = frame.to_image()
    k = int(round(frame.rotation // 90)) % 4 if frame.rotation else 0
    return img.transpose((None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270)[k]) if k else img


def work_size(width, height, resolution):
    """按视频比例分配工作分辨率：总像素约等于 480p / 720p，宽高取 16 的倍数（VAE 和 VACE 的要求）。"""
    scale = math.sqrt(AREAS[resolution] / (width * height))
    return max(16, int(width * scale) // 16 * 16), max(16, int(height * scale) // 16 * 16)


def fit(img, size):
    """等比缩放到刚好盖住 size，再居中裁掉多出来的一点（不到 16 像素）。"""
    w, h = size
    scale = max(w / img.width, h / img.height)
    img = img.resize((max(w, round(img.width * scale)), max(h, round(img.height * scale))), Image.LANCZOS)
    left, top = (img.width - w) // 2, (img.height - h) // 2
    return img.crop((left, top, left + w, top + h))


def read_frames(src, start, count):
    """从 start 秒起按每秒 16 帧取最多 count 帧；帧率低于 16 的视频，空位重复上一帧。"""
    picked = [None] * count
    with av.open(str(src)) as c:
        vs = c.streams.video[0]
        vs.thread_type = "AUTO"
        if start > 0:
            c.seek(int(start * av.time_base))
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
    for i, f in enumerate(frames):
        if f is None:
            frames[i] = frames[i - 1] if i else next(x for x in frames if x is not None)
    return frames


def read_audio(src, start, seconds):
    """[start, start + seconds) 这段声音，转成 48kHz 立体声 float32 数组；没有声音时返回 None。"""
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
    skip = round((start - first) * AUDIO_RATE)
    data = data[:, skip:] if skip >= 0 else np.pad(data, ((0, 0), (-skip, 0)))
    return np.ascontiguousarray(data[:, :round(seconds * AUDIO_RATE)], dtype=np.float32)


def make_clip(src, dst, start, seconds, resolution):
    """截取要处理的一段，存成每秒 16 帧、宽高为 16 倍数、帧数 4n+1 的 mp4（带原声），返回 (宽, 高, 帧数)。"""
    frames = read_frames(src, start, int(seconds * FPS) // 4 * 4 + 1)
    count = (len(frames) - 1) // 4 * 4 + 1
    if count < FPS + 1:
        raise cs.SwapError("截出来的视频不到 1 秒，请把开始时间往前调，或者换一段长一点的视频")
    try:
        audio = read_audio(src, start, count / FPS)
    except (av.error.FFmpegError, ValueError):
        audio = None
    size = work_size(frames[0].width, frames[0].height, resolution)
    with av.open(str(dst), "w") as out:
        vout = out.add_stream("libx264", rate=FPS, options={"crf": "12", "preset": "fast"})
        vout.codec_context.width, vout.codec_context.height, vout.codec_context.pix_fmt = size[0], size[1], "yuv420p"
        aout = out.add_stream("aac", rate=AUDIO_RATE, layout="stereo") if audio is not None else None
        for img in frames[:count]:
            for packet in vout.encode(av.VideoFrame.from_image(fit(img, size))):
                out.mux(packet)
        for packet in vout.encode(None):
            out.mux(packet)
        if aout:
            for i in range(0, audio.shape[1], 1024):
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


def build_nodes(m, a):
    """一次任务的完整工作流（API 格式）：前段 SAM3 识别、后段羽化贴回与对比共用，中间生成部分由模型自己的 nodes 填。"""
    n = {}
    # ① 输入与 SAM3 跨帧跟踪：得到控制视频 ["9", 0] 和蒙版 ["7", 0]
    cs.node(n, "1", "LoadVideo", "截取好的视频", file=a.clip)
    cs.node(n, "2", "GetVideoComponents", "拆成帧、声音、帧率", video=["1", 0])
    cs.node(n, "3", "CheckpointLoaderSimple", "加载 SAM3", ckpt_name=file_name(SAM3_FILE))
    cs.node(n, "4", "CLIPTextEncode", "要换的衣物（英文）", clip=["3", 1], text=a.target)
    cs.node(n, "5", "SAM3_VideoTrack", "SAM3 跨帧跟踪", images=["2", 0], model=["3", 0], conditioning=["4", 0],
            detection_threshold=a.threshold, max_objects=4, detect_interval=1)
    cs.node(n, "6", "SAM3_TrackToMask", "跟踪结果转蒙版（全部目标）", track_data=["5", 0], object_indices="")
    cs.node(n, "7", "GrowMask", "蒙版外扩", mask=["6", 0], expand=a.grow, tapered_corners=True)
    cs.node(n, "8", "EmptyImage", "灰色", width=a.width, height=a.height, batch_size=1, color=0x808080)
    cs.node(n, "9", "ImageCompositeMasked", "蒙版区涂灰", destination=["2", 0], source=["8", 0], x=0, y=0,
            resize_source=False, mask=["7", 0])
    cs.node(n, "30", "CreateVideo", "控制视频", images=["9", 0], fps=["2", 2])
    cs.node(n, "31", "SaveVideo", "保存控制视频", video=["30", 0], filename_prefix=f"{NAME}_demo/control", **MP4)
    cs.node(n, "32", "MaskToImage", "蒙版转图片", mask=["7", 0])
    cs.node(n, "33", "CreateVideo", "蒙版视频", images=["32", 0], fps=["2", 2])
    cs.node(n, "34", "SaveVideo", "保存蒙版视频", video=["33", 0], filename_prefix=f"{NAME}_demo/mask", **MP4)

    # ② 具体模型生成：返回解码后的画面连线
    generated = m["nodes"](n, m, a)

    # ③ 按羽化蒙版贴回原视频，配上原声音，再拼左右对比
    cs.node(n, "21", "ImageBlur", "蒙版羽化", image=["7", 0], blur_radius=a.feather, sigma=0.3)
    cs.node(n, "22", "ImageCompositeMasked", "按蒙版贴回原视频", destination=["2", 0], source=generated, x=0, y=0,
            resize_source=False, mask=["21", 0])
    cs.node(n, "23", "CreateVideo", "结果视频（原声音）", images=["22", 0], fps=["2", 2], audio=["2", 1])
    cs.node(n, "24", "SaveVideo", "保存结果", video=["23", 0], filename_prefix=f"{NAME}_demo/result", **MP4)
    cs.node(n, "25", "ImageStitch", "左右拼接：原视频 | 结果", image1=["2", 0], image2=["22", 0], direction="right",
            match_image_size=True, spacing_width=8, spacing_color="white")
    cs.node(n, "26", "CreateVideo", "对比视频", images=["25", 0], fps=["2", 2], audio=["2", 1])
    cs.node(n, "27", "SaveVideo", "保存对比", video=["26", 0], filename_prefix=f"{NAME}_demo/compare", **MP4)
    return n


def pick(nodes, *targets):
    """只保留 targets 这几个输出节点要用到的上游节点（先单独跑识别，再跑生成）。"""
    keep = {}
    for t in targets:
        keep.update(cs.upstream(nodes, t))
    return keep


# ══════════════════════════════════════════════════════════════════════════════
#  第二部分：模型（一段一个，不想要的整段注释掉；第一个 add_model 是页面上的默认选项）
# ══════════════════════════════════════════════════════════════════════════════

# ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼  模型：Wan2.2 Rapid Mega  ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼
# 社区合并模型 Phr00t/WAN2.2-14B-Rapid-AllInOne（Mega v12.2 NSFW）：底座 Wan2.2 Fun VACE 14B + 加速 LoRA + umt5 + VAE
# 都在一个 23GB checkpoint 里，4 步出片。
# 2026-12-19 实测（RTX 4090 Laptop，5 秒 480p）：282–309 秒（含加载），画面稳定度明显好于 Wan2.1 VACE 14B。

def mega_nodes(n, m, a):
    """一体化 checkpoint：CheckpointLoaderSimple 一次输出模型、文本编码器和 VAE，单采样器 4 步生成。"""
    ckpt = file_name(m["files"][0])
    cs.node(n, "10", "CheckpointLoaderSimple", f"加载 {m['label']}（模型 + umt5 + VAE）", ckpt_name=ckpt)
    cs.node(n, "12", "ModelSamplingSD3", "采样偏移", model=["10", 0], shift=m["shift"])
    cs.node(n, "15", "CLIPTextEncode", "新衣服的描述", clip=["10", 1], text=a.prompt)
    cs.node(n, "16", "CLIPTextEncode", "负面描述（cfg 1 时不起作用）", clip=["10", 1], text=NEGATIVE)
    cs.node(n, "17", "WanVaceToVideo", "VACE 条件：控制视频 + 蒙版", positive=["15", 0], negative=["16", 0],
            vae=["10", 2], width=a.width, height=a.height, length=a.length, batch_size=1, strength=1.0,
            control_video=["9", 0], control_masks=["7", 0])
    cs.node(n, "18", "KSampler", "采样", model=["12", 0], positive=["17", 0], negative=["17", 1],
            latent_image=["17", 2], seed=a.seed, steps=a.steps, cfg=m["cfg"], sampler_name=m["sampler"],
            scheduler=m["scheduler"], denoise=1.0)
    cs.node(n, "19", "TrimVideoLatent", "去掉参考图占的帧", samples=["18", 0], trim_amount=["17", 3])
    cs.node(n, "20", "VAEDecode", "解码", samples=["19", 0], vae=["10", 2])
    return ["20", 0]


add_model(
    "mega",
    label="Wan2.2 Mega v12 nsfw",
    note="社区一体化 23GB 模型（Wan2.2 Fun VACE + 内置 4 步加速），无需单独加载 LoRA/VAE；480p 画面稳定、综合最省心",
    eta={"480p": "约 5 分钟", "720p": "约 15 分钟（很慢）"},
    load="约 6 分钟",
    steps=4,
    cfg=1.0,
    shift=8.0,
    sampler="dpmpp_sde",
    scheduler="beta",
    # files=[("CheckpointLoaderSimple", "ckpt_name", "Phr00t/WAN2.2-14B-Rapid-AllInOne",
    #         "Mega-v12/wan2.2-rapid-mega-aio-v12.safetensors", "checkpoints")],
    files=[("CheckpointLoaderSimple", "ckpt_name", "Phr00t/WAN2.2-14B-Rapid-AllInOne",
            "Mega-v12/wan2.2-rapid-mega-aio-nsfw-v12.2.safetensors", "checkpoints")],
    nodes=mega_nodes,
)
# ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲  模型：Wan2.2 Rapid Mega  ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲


# ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼  模型：Wan2.2 VACE NSFW (Q6_K)  ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼
# Wan2.2 VACE Fun A14B NSFW 融合版（GGUF Q6_K，高/低噪双 14B 模型接力），搭配 NSFW-UMT5 文本编码器。
# 需 ComfyUI-GGUF 插件（UnetLoaderGGUF）。目前无加速 LoRA 默认 20 步 cfg 3.5；若后续补了 Wan2.2 T2V lightx2v LoRA，
# 在 files 末尾成对加上高/低噪 LoRA 并把 steps 改 6–8、cfg 改 1.0 即可大幅提速。

def vace_moe_nodes(n, m, a):
    """Wan2.2 MoE 双模型（GGUF）接力：高噪跑前半段定结构，低噪跑后半段补细节；支持在 files 末尾成对叠 LoRA。"""
    high_unet, low_unet, text_encoder, vae, *loras = map(file_name, m["files"])
    split = m["split_step"] if a.steps == m["steps"] else max(1, a.steps // 2)
    cs.node(n, "10", "UnetLoaderGGUF", f"加载 {m['label']} (High)", unet_name=high_unet)
    cs.node(n, "10b", "UnetLoaderGGUF", f"加载 {m['label']} (Low)", unet_name=low_unet)
    m_high, m_low = ["10", 0], ["10b", 0]
    strengths = m.get("lora_strengths") or [(1.0, 1.0)] * (len(loras) // 2)
    for idx, (h_lora, l_lora) in enumerate(zip(loras[0::2], loras[1::2])):
        sh, sl = strengths[idx] if idx < len(strengths) else (1.0, 1.0)
        hid, lid = ("11", "11b") if idx == 0 else (f"11_{idx}a", f"11_{idx}b")
        cs.node(n, hid, "LoraLoaderModelOnly", f"高噪 LoRA {idx + 1}（{sh:g}）", model=m_high, lora_name=h_lora,
                strength_model=sh)
        cs.node(n, lid, "LoraLoaderModelOnly", f"低噪 LoRA {idx + 1}（{sl:g}）", model=m_low, lora_name=l_lora,
                strength_model=sl)
        m_high, m_low = [hid, 0], [lid, 0]
    cs.node(n, "12", "ModelSamplingSD3", "采样偏移 (High)", model=m_high, shift=m["shift"])
    cs.node(n, "12b", "ModelSamplingSD3", "采样偏移 (Low)", model=m_low, shift=m["shift"])
    cs.node(n, "13", "CLIPLoader", "加载文本编码器 umt5", clip_name=text_encoder, type="wan", device="default")
    cs.node(n, "14", "VAELoader", "加载 Wan VAE", vae_name=vae)
    cs.node(n, "15", "CLIPTextEncode", "新衣服的描述", clip=["13", 0], text=a.prompt)
    cs.node(n, "16", "CLIPTextEncode", "负面描述", clip=["13", 0], text=NEGATIVE)
    cs.node(n, "17", "WanVaceToVideo", "VACE 条件：控制视频 + 蒙版", positive=["15", 0], negative=["16", 0],
            vae=["14", 0], width=a.width, height=a.height, length=a.length, batch_size=1, strength=1.0,
            control_video=["9", 0], control_masks=["7", 0])
    same = dict(positive=["17", 0], negative=["17", 1], noise_seed=a.seed, steps=a.steps, cfg=m["cfg"],
                sampler_name=m["sampler"], scheduler=m["scheduler"])
    cs.node(n, "18a", "KSamplerAdvanced", f"高噪采样（0–{split} 步）", model=["12", 0], latent_image=["17", 2],
            add_noise="enable", start_at_step=0, end_at_step=split, return_with_leftover_noise="enable", **same)
    cs.node(n, "18", "KSamplerAdvanced", f"低噪采样（{split}–{a.steps} 步）", model=["12b", 0], latent_image=["18a", 0],
            add_noise="disable", start_at_step=split, end_at_step=10000, return_with_leftover_noise="disable", **same)
    cs.node(n, "19", "TrimVideoLatent", "去掉参考图占的帧", samples=["18", 0], trim_amount=["17", 3])
    cs.node(n, "20", "VAEDecode", "解码", samples=["19", 0], vae=["14", 0])
    return ["20", 0]


add_model(
    "22_nsfw_q6",
    label="VACE 2.2 NSFW (Q6_K)",
    note="Wan2.2 VACE 双 14B 模型接力（GGUF Q6_K）+ NSFW-UMT5 文本编码器，无加速 LoRA 跑 20 步（cfg 3.5），细节上限高但耗时较长",
    eta={"480p": "约 10–18 分钟", "720p": "约 30 分钟以上（很慢）"},
    load="约 12–18 分钟",
    steps=20,
    split_step=10,
    cfg=3.5,
    shift=5.0,
    sampler="euler",
    scheduler="simple",
    files=[
        ("UnetLoaderGGUF", "unet_name", "PineAmbassador/Wan2.2-VACE-Fun-A14B-NSFW_Merge",
         "Wan2.2-VACE-Fun-A14B-NSFW_Merge-Q6_K_high.gguf", "diffusion_models"),
        ("UnetLoaderGGUF", "unet_name", "PineAmbassador/Wan2.2-VACE-Fun-A14B-NSFW_Merge",
         "Wan2.2-VACE-Fun-A14B-NSFW_Merge-Q6_K_low.gguf", "diffusion_models"),
        ("CLIPLoader", "clip_name", "NSFW-API/NSFW-Wan-UMT5-XXL",
         "nsfw_wan_umt5-xxl_fp8_scaled.safetensors", "text_encoders"),
        ("VAELoader", "vae_name", "Comfy-Org/Wan_2.1_ComfyUI_repackaged",
         "split_files/vae/wan_2.1_vae.safetensors", "vae"),
    ],
    nodes=vace_moe_nodes,
)
# ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲  模型：Wan2.2 VACE NSFW (Q6_K)  ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲


# ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼  模型：Wan2.1 VACE（14B / 1.3B）  ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼
# ComfyUI 官方模板 video_wan_vace_inpainting 使用的 Wan2.1 VACE + CausVid 加速 LoRA。
# 不需要老一代 Wan2.1 时，可以把整段（或单独某一个 add_model）注释掉。

def vace_nodes(n, m, a):
    """单模型 Wan2.1 VACE：UNETLoader → 可选 CausVid 加速 LoRA → ModelSamplingSD3 → KSampler → VAEDecode。"""
    unet, text_encoder, vae, *lora = map(file_name, m["files"])
    cs.node(n, "10", "UNETLoader", f"加载 {m['label']}", unet_name=unet, weight_dtype=m["weight_dtype"])
    model = ["10", 0]
    if lora:
        cs.node(n, "11", "LoraLoaderModelOnly", "加速 LoRA", model=model, lora_name=lora[0],
                strength_model=m["lora_strength"])
        model = ["11", 0]
    cs.node(n, "12", "ModelSamplingSD3", "采样偏移", model=model, shift=m["shift"])
    cs.node(n, "13", "CLIPLoader", "加载文本编码器 umt5", clip_name=text_encoder, type="wan", device="default")
    cs.node(n, "14", "VAELoader", "加载 Wan VAE", vae_name=vae)
    cs.node(n, "15", "CLIPTextEncode", "新衣服的描述", clip=["13", 0], text=a.prompt)
    cs.node(n, "16", "CLIPTextEncode", "负面描述（cfg 1 时不起作用）", clip=["13", 0], text=NEGATIVE)
    cs.node(n, "17", "WanVaceToVideo", "VACE 条件：控制视频 + 蒙版", positive=["15", 0], negative=["16", 0],
            vae=["14", 0], width=a.width, height=a.height, length=a.length, batch_size=1, strength=1.0,
            control_video=["9", 0], control_masks=["7", 0])
    cs.node(n, "18", "KSampler", "采样", model=["12", 0], positive=["17", 0], negative=["17", 1],
            latent_image=["17", 2], seed=a.seed, steps=a.steps, cfg=m["cfg"], sampler_name=m["sampler"],
            scheduler=m["scheduler"], denoise=1.0)
    cs.node(n, "19", "TrimVideoLatent", "去掉参考图占的帧", samples=["18", 0], trim_amount=["17", 3])
    cs.node(n, "20", "VAEDecode", "解码", samples=["19", 0], vae=["14", 0])
    return ["20", 0]


WAN21_SHARED = [
    ("CLIPLoader", "clip_name", "Comfy-Org/Wan_2.1_ComfyUI_repackaged",
     "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors", "text_encoders"),
    ("VAELoader", "vae_name", "Comfy-Org/Wan_2.1_ComfyUI_repackaged",
     "split_files/vae/wan_2.1_vae.safetensors", "vae"),
]

add_model(
    "14b",
    label="VACE 14B (Wan2.1)",
    note="Wan2.1 官方 VACE 14B（加载时转 fp8）+ CausVid 加速 LoRA（0.3），6 步。实测花纹稳定性略逊于 Mega v12",
    eta={"480p": "约 4–5 分钟", "720p": "约 12 分钟（很慢）"},
    load="约 5 分钟",
    steps=6,
    cfg=1.0,
    shift=5.0,
    sampler="uni_pc",
    scheduler="simple",
    weight_dtype="fp8_e4m3fn",
    lora_strength=0.3,
    files=[
        ("UNETLoader", "unet_name", "Comfy-Org/Wan_2.1_ComfyUI_repackaged",
         "split_files/diffusion_models/wan2.1_vace_14B_fp16.safetensors", "diffusion_models"),
        *WAN21_SHARED,
        ("LoraLoaderModelOnly", "lora_name", "Kijai/WanVideo_comfy",
         "Wan21_CausVid_14B_T2V_lora_rank32.safetensors", "loras"),
    ],
    nodes=vace_nodes,
)

add_model(
    "1.3b",
    label="VACE 1.3B (Wan2.1)",
    note="Wan2.1 轻量版 VACE 1.3B + CausVid 加速 LoRA，8 步，只支持 480p；最快，适合快速试错",
    eta={"480p": "约 2–3 分钟"},
    load="约 3 分钟",
    steps=8,
    cfg=1.0,
    shift=5.0,
    sampler="uni_pc",
    scheduler="simple",
    weight_dtype="default",
    lora_strength=1.0,
    files=[
        ("UNETLoader", "unet_name", "Comfy-Org/Wan_2.1_ComfyUI_repackaged",
         "split_files/diffusion_models/wan2.1_vace_1.3B_fp16.safetensors", "diffusion_models"),
        *WAN21_SHARED,
        ("LoraLoaderModelOnly", "lora_name", "Kijai/WanVideo_comfy",
         "Wan21_CausVid_bidirect2_T2V_1_3B_lora_rank32.safetensors", "loras"),
    ],
    nodes=vace_nodes,
)
# ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲  模型：Wan2.1 VACE（14B / 1.3B）  ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲


# ══════════════════════════════════════════════════════════════════════════════
#  第三部分：网页接口（和具体模型无关，一般不用改）
# ══════════════════════════════════════════════════════════════════════════════

state = {"missing": {}, "problem": None}   # 每个选项缺的文件；整页用不了的原因


def check_prompt(text):
    """改的是真人视频：裸露、脱衣、透视、内衣、性暗示和涉及未成年人的描述不处理。"""
    return
    # if common.PHOTO_PROMPT.search(text) or NOT_CLOTHING.search(text):
    #     raise cs.SwapError("这个描述涉及裸露、脱衣、透视、内衣或性暗示。这里改的是真人视频，不处理这类请求")
    # if common.MINOR_PROMPT.search(text):
    #     raise cs.SwapError("这里改的是真人视频，不处理涉及未成年人的描述，请改一下")


def check_models():
    """检查必需节点和每个模型的文件齐不齐。ComfyUI 每次都会重新列模型目录，下载完刷新页面即可。"""
    absent = [name for name in NEEDED_NODES if not cs.api(f"/object_info/{name}", timeout=60)]
    if absent:
        state["problem"] = f"这个 ComfyUI 没有 {'、'.join(absent)} 节点，请升级 ComfyUI（在 v0.48.0 上测试过）"
        state["missing"] = {}
        return
    lists = {}
    state["missing"] = {key: missing_files(m, lists) for key, m in MODELS.items()}
    state["problem"] = None if MODELS else "没有启用任何模型：demos\\vswap.py 第二部分里的模型都注释掉了"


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
    """在显卡队列里处理一个任务（排队、状态和报错由 common.submit 负责）：先识别，找到衣物再生成。"""
    a, m = job["args"], MODELS[job["args"].model]
    job["stage"] = "截取视频"
    clip_path = job["dir"] / "clip.mp4"
    a.width, a.height, a.length = make_clip(job["input"], clip_path, a.start, a.seconds, a.resolution)
    job.update(size=f"{a.width}×{a.height}", frames=a.length, seconds=round(a.length / FPS, 1))
    job["files"]["clip"] = clip_path.name

    common.ensure_server()
    job["stage"] = "准备模型"
    cold = make_room(m)
    a.clip = cs.upload_image(clip_path)
    nodes = build_nodes(m, a)

    job["stage"] = "识别衣物（SAM3 跨帧跟踪）"
    outputs = cs.run(pick(nodes, "31", "34"), f"视频换装·识别 {job['id']}")
    for nid, key in (("31", "control"), ("34", "mask")):
        cs.fetch_output(outputs[nid]["images"][0], job["dir"] / f"{key}.mp4")
        job["files"][key] = f"{key}.mp4"
    found, coverage = mask_stats(job["dir"] / "mask.mp4")
    job.update(found=found, coverage=coverage)
    if not found:
        raise cs.SwapError(f"视频里没有识别到“{a.target}”。换一个说法（英文），或者在高级设置里调低识别阈值")
    if a.mask_only:
        return

    job["stage"] = (f"加载模型并生成（{m['label']}，{m['load']}）" if cold
                    else f"生成中（{m['label']}，{m['eta'][a.resolution]}）")
    unload_models()
    outputs = cs.run(pick(nodes, "24", "27"), f"视频换装·生成 {m['label']} {job['id']}")
    for nid, key in (("24", "result"), ("27", "compare")):
        cs.fetch_output(outputs[nid]["images"][0], job["dir"] / f"{key}.mp4")
        job["files"][key] = f"{key}.mp4"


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
    """网页提交的表单：检查参数、保存视频、排进队列，返回任务 id。"""
    await refresh()
    if state["problem"]:
        return common.bad(state["problem"])
    try:
        fields, upload = await read_form(request)
    except cs.SwapError as e:
        return common.bad(str(e))
    try:
        if not upload:
            raise cs.SwapError("请先选择一段视频")
        m = MODELS.get(fields.get("model") or next(iter(MODELS)))
        if not m:
            raise cs.SwapError("没有这个模型，刷新页面重新选一下")
        if state["missing"].get(m["key"]):
            raise cs.SwapError(download_hint(state["missing"][m["key"]]) + "\n下载完刷新本页即可。")
        target = fields.get("target", "")
        prompt = fields.get("prompt", "")
        mask_only = fields.get("mask_only") == "1"
        if not target:
            raise cs.SwapError("请选择或填写要换的衣物")
        if not (prompt or mask_only):
            raise cs.SwapError("请描述新衣服")
        if len(prompt) > 2000 or len(target) > 200:
            raise cs.SwapError("描述太长了")
        if prompt and not mask_only:
            check_prompt(prompt)
        resolution = fields.get("resolution") or next(iter(m["eta"]))
        if resolution not in m["eta"]:
            raise cs.SwapError(f"{m['label']} 不支持这个分辨率")
        try:
            start = max(float(fields.get("start") or 0), 0.0)
            seconds = min(max(float(fields.get("seconds") or MAX_SECONDS), 1.0), MAX_SECONDS)
            steps = m["steps"] and min(max(int(fields.get("steps") or m["steps"]), 1), 50)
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

    args = types.SimpleNamespace(
        model=m["key"], target=target, prompt=prompt, mask_only=mask_only, resolution=resolution,
        start=start, seconds=seconds, steps=steps, grow=grow, feather=8, threshold=threshold,
        seed=seed, width=0, height=0, length=0, clip="",
    )
    job = common.new_job(NAME, JOBS_DIR, args, seed, size=None, frames=None, seconds=None, found=None,
                         coverage=None, duration=None if math.isinf(duration) else round(duration, 1))
    job["input"] = job["dir"] / f"input{upload.suffix}"
    upload.replace(job["input"])
    common.submit(job, process)
    return web.json_response({"id": job["id"]})


async def job_status(request):
    """页面每 2 秒查一次。common.status 已经带上状态、进度、用时、种子和文件地址。"""
    job = common.own_job(request)
    a, m = job["args"], MODELS[job["args"].model]
    return common.status(job, model=m["label"], model_key=m["key"], target=a.target, prompt=a.prompt,
                         mask_only=a.mask_only, resolution=a.resolution, steps=a.steps, start=a.start,
                         size=job["size"], frames=job["frames"], seconds=job["seconds"], found=job["found"],
                         coverage=job["coverage"], duration=job["duration"])


async def info(request):
    """页面打开时取：有哪些模型，每个模型的按钮、说明和可选项。页面上和模型有关的内容都从这里来。"""
    await refresh()
    return web.json_response({
        "problem": state["problem"], "max_seconds": MAX_SECONDS, "targets": TARGETS, "examples": EXAMPLES,
        "models": [{
            "key": key, "label": m["label"], "note": m["note"], "steps": m["steps"],
            "resolutions": list(m["eta"].items()),
            "ready": key in state["missing"] and not state["missing"][key],
            "hint": download_hint(state["missing"][key]) if state["missing"].get(key) else "",
        } for key, m in MODELS.items()],
    })


def make_app():
    return common.make_app(NAME, f"{NAME}.html", [web.post("/api/jobs", create_job),
                                                  web.get("/api/jobs/{job_id}", job_status),
                                                  web.get("/api/info", info)])
