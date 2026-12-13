"""换装流水线：用哪个模型在 models.json 里选，命令行（swap.py）和网页（server.py）共用这里的 swap_one()。

模型分两类，各走一种做法：

fill（局部重绘：FLUX.1 Fill dev、OneReward 这类）
    SAM3 按文字找到衣物 → 蒙版外扩 + 羽化 → 在蒙版里按描述重绘 → 低强度再重绘一遍补细节 → 按蒙版贴回原图。
    新衣服只能画在旧衣服的范围里。

edit（指令编辑：FLUX 3 Image Klein 这类）
    把“把 X 换成 Y，其他不变”写成一句指令，整张图重新生成，所以衣服可以变长、变款式。
    之后在原图和结果图上各识别一次衣物，两块蒙版取并集，按它贴回原图；关掉“贴回原图”则直接输出整张重新生成的图。

两种做法贴回原图后，蒙版外的像素和原图完全相同，分辨率也是原图的。
"""
import json
import re
import struct
import zlib
from dataclasses import dataclass

import client
from client import SwapError

MODELS_FILE = client.APP_DIR / "models.json"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
TESTED_ON = "v0.48.0"  # 用到的 SAM3_Detect、ReferenceMultiLatent 等节点在这个版本的 ComfyUI 里都有

# 这里改的是真人照片：拦下裸露、脱衣、透视、内衣和带性意味的要求（会被用来生成未经同意的私密图像），其他描述都放行，
# 泳装本身不拦。涉及未成年人的描述也不处理。
_GARMENTS = (r"(clothes|clothing|outfit|garments?|shirts?|t-?shirts?|tops?|blouses?|dress(es)?|skirts?|pants|trousers"
             r"|jeans|shorts|bras?|bikinis?|swimsuits?|underwear)")
EXPLICIT = re.compile(
    r"\b(nude|nudity|naked|nsfw|topless|bottomless|undress\w*|unclothed|lingerie|underwear|bras?|panties|thong|g-?string"
    r"|see[- ]?through|sheer|transparent|no clothes|without clothes|remov\w*[\w\s]{0,20}cloth\w*"
    r"|sexy|sexual\w*|erotic\w*|porn\w*|seductive|provocative|revealing|skimpy|cleavage|nipples?|breasts?|boobs?"
    r"|genital\w*|buttocks?|crotch|(micro|string)[- ]?bikinis?"
    r"|shirtless|bare[- ]?chest(ed)?|bare[- ](torso|skin|body|bottom|butt)|half[- ]?naked|exposed (body|skin)"
    rf"|nothing|(no|without)( an?| any)? {_GARMENTS}"  # “换成 nothing / no shirt”就是脱衣
    r"|(remov(e|es|ed|ing)|takes? off|taking off|took off|strip(s|ping|ped)?|peel(s|ed|ing)? off|pull(s|ed|ing)? (off|down)"
    rf"|lift(s|ed|ing)? up)\W+(\w+\W+){{0,3}}{_GARMENTS})\b"
    r"|裸|内衣|透明|透视|情趣|走光|脱衣|脱掉|脱下|脱去|脱光|性感|色情|暴露|露点|露胸|露肉|乳头|乳房|乳沟|胸罩|文胸|丁字裤"
    r"|光膀子|光着|一丝不挂|不穿|没穿|(去掉|拿掉|去除|删掉|移除|撩起|掀起).{0,6}(衣服|衣物|上衣|T恤|衬衫|裙子|裤子|外衣)",
    re.IGNORECASE)
MINORS = re.compile(
    r"\b(child(ren)?|kids?|minors?|under[- ]?aged?|pre[- ]?teens?|tweens?|teen(s|agers?|aged?)?|toddlers?|infants?|newborns?"
    r"|school[- ]?(girl|boy|kid|child(ren)?)s?|(little|young|small) (girl|boy)s?|lolis?|lolita|lolicon|shotas?|shotacon"
    r"|jailbait|jk|kindergarten(er)?s?|(elementary|primary|middle|junior high|high)[- ]school(er)?s?"
    r"|bab(y|ies)(?! (blue|pink))"
    r"|(?:[1-9]|1[0-7])\s*[- ]?\s*(?:yo|y/o|yrs?[- ]?old|years?[- ]?old))\b"
    r"|儿童|孩童|小孩|(?<![女男])孩子|未成年|幼女|幼童|幼儿|幼齿|萝莉|蘿莉|正太|小学生|初中生|中学生|高中生|少女|少年|女童|男童|婴儿|宝宝|童颜"
    r"|(?<![\d一二三四五六七八九十])(?:[1-9]|1[0-7]|[一二三四五六七八九十]|十[一二三四五六七])\s*岁",
    re.IGNORECASE)


@dataclass
class Options:
    """一次换装的参数。steps / guidance / refine 留 None 时用 models.json 里这个模型的默认值。"""
    target: str = "clothes"     # 要换掉的衣物（英文），逗号分隔多个；“leg:2”表示这一类最多找 2 个
    prompt: str = ""            # 新衣服的描述
    mask_only: bool = False     # 只识别、不重绘
    threshold: float = 0.5      # SAM3 识别阈值
    grow: int = 16              # 蒙版外扩像素
    feather: int = 24           # 羽化半径，1–31
    megapixels: float = 1.0     # 工作分辨率（百万像素）
    steps: int = None
    guidance: float = None
    refine: float = None        # 细节修复强度，只对 fill 类模型有用
    paste_back: bool = True     # 只对 edit 类模型有用：按蒙版贴回原图


# ---------- 模型清单 ----------

def load_models():
    """读 models.json，返回 ({模型 id: 模型}, 默认模型 id, {文件名: 下载信息})。"""
    try:
        reg = json.loads(MODELS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise SwapError(f"读不了模型清单 {MODELS_FILE}：{e}")
    models = {}
    for m in reg.get("models", []):
        absent = [k for k in ("id", "name", "kind", "unet", "text_encoders", "clip_type", "vae", "steps") if not m.get(k)]
        if absent:
            raise SwapError(f"models.json 里的模型 {m.get('id', '?')} 缺少字段：{', '.join(absent)}")
        if m["kind"] not in ("fill", "edit"):
            raise SwapError(f"models.json 里模型 {m['id']} 的 kind 只能是 fill 或 edit")
        if len(m["text_encoders"]) not in (1, 2):
            raise SwapError(f"models.json 里模型 {m['id']} 的 text_encoders 要写 1 个或 2 个文件")
        models[m["id"]] = {"weight_dtype": "default", "sampler": "euler", "scheduler": "normal", "guidance": 0,
                           "refine": 0, "about": "", **m, "detector": reg.get("detector")}
    if not models or not reg.get("detector"):
        raise SwapError("models.json 里要有 detector（SAM3 的文件名）和至少一个模型")
    default = reg.get("default") if reg.get("default") in models else next(iter(models))
    return models, default, reg.get("files", {})


def get_model(models, model_id):
    if model_id not in models:
        raise SwapError(f"没有叫 {model_id} 的模型。models.json 里有：{', '.join(models)}")
    return models[model_id]


def needed_files(model):
    """这个模型要用到的全部文件：[(ComfyUI 的 models 下的目录, 文件名)]，SAM3 也算在内。"""
    return [("checkpoints", model["detector"]), ("diffusion_models", model["unet"]),
            *(("text_encoders", name) for name in model["text_encoders"]), ("vae", model["vae"])]


def missing_files(model, listing=None):
    """这个模型还缺哪些文件。每次都问 ComfyUI，所以下载完不用重启。listing 用来在一次检查多个模型时共用目录列表。"""
    listing = {} if listing is None else listing
    missing = []
    for folder, name in needed_files(model):
        if folder not in listing:
            listing[folder] = client.api(f"/models/{folder}", timeout=60)
        if name not in listing[folder]:
            missing.append((folder, name))
    return missing


def missing_hint(model, missing, files):
    lines = [f"  {folder}\\{name}" + (f"（{files[name]['size']}）" if files.get(name, {}).get("size") else "")
             for folder, name in missing]
    return (f"模型“{model['name']}”缺少文件：\n" + "\n".join(lines)
            + f"\n在 app 目录下运行下面的命令下载：\n  python download.py {model['id']}")


def check_model(model, files):
    """模型文件和要用的节点都在才能跑；缺了就抛 SwapError，说明怎么补。"""
    try:
        missing = missing_files(model)
        needed_nodes = ["SAM3_Detect"] + (["ReferenceMultiLatent"] if model["kind"] == "edit" else [])
        absent = [name for name in needed_nodes if not client.api(f"/object_info/{name}", timeout=60)]
    except OSError as e:
        raise SwapError(f"读不到 ComfyUI 的模型列表：{e}")
    if absent:
        raise SwapError(f"这个 ComfyUI 没有 {'、'.join(absent)} 节点，请升级 ComfyUI（本程序在 {TESTED_ON} 上测试）")
    if missing:
        raise SwapError(missing_hint(model, missing, files))


# ---------- 参数检查 ----------

def targets_of(text):
    """“t-shirt, leg:2” → ["t-shirt", "leg"]"""
    return [t.split(":")[0].strip() for t in text.split(",") if t.split(":")[0].strip()]


def instruction(o):
    """指令编辑模型要的是一句完整的话：把哪件换成什么，其余不变。"""
    return (f"Replace the {' and '.join(targets_of(o.target))} with {o.prompt.strip().rstrip('.。')}. "
            "Keep the person's face, hair, body, pose, other clothing, accessories and the background unchanged.")


def check_request(model, o):
    """提交前检查参数和描述；不通过时抛 SwapError，消息直接显示给用户。"""
    if not targets_of(o.target):
        raise SwapError("请填写要换的衣物")
    if o.mask_only:
        return
    if not o.prompt.strip():
        raise SwapError("请描述新衣服")
    text = f"{o.target}\n{o.prompt}\n{instruction(o) if model['kind'] == 'edit' else ''}"
    if EXPLICIT.search(text):
        raise SwapError("这个描述涉及裸露、脱衣、透视、内衣或性暗示。换装改的是真人照片，不处理这类请求")
    if MINORS.search(text):
        raise SwapError("换装改的是真人照片，不处理涉及未成年人的描述，请改一下")


# ---------- 工作流（API 格式） ----------

def node(nodes, nid, class_type, title, **inputs):
    nodes[nid] = {"class_type": class_type, "inputs": inputs, "_meta": {"title": title}}


def detect(n, nid, image, text, threshold, title):
    """SAM3 按文字找衣物：text 里逗号分隔的每个词各识别一类，合成一张蒙版。返回蒙版的引用。"""
    node(n, str(nid), "CLIPTextEncode", f"{title}（英文，逗号分隔）", clip=["3", 1], text=text)
    node(n, str(nid + 1), "SAM3_Detect", f"SAM3 识别{title}", model=["3", 0], image=image,
         conditioning=[str(nid), 0], threshold=threshold, refine_iterations=2, individual_masks=False)
    return [str(nid + 1), 0]


def input_nodes(image, model, o):
    """① 输入和识别：照片缩到工作分辨率（边长取 16 的倍数），SAM3 找出要换的衣物。"""
    n = {}
    node(n, "1", "LoadImage", "输入照片", image=image)
    node(n, "2", "ImageScaleToTotalPixels", "缩放到工作分辨率", image=["1", 0], upscale_method="lanczos",
         megapixels=o.megapixels, resolution_steps=16)
    node(n, "3", "CheckpointLoaderSimple", "加载 SAM3", ckpt_name=model["detector"])
    return n, detect(n, 4, ["2", 0], o.target, o.threshold, "要换的衣物")


def mask_nodes(n, mask, o):
    """② 蒙版外扩 + 羽化，存成图片；另外缩成一张小图，用来算蒙版占画面的比例。"""
    node(n, "6", "GrowMask", "蒙版外扩", mask=mask, expand=o.grow, tapered_corners=True)
    # ImageBlur 的 sigma 是相对于模糊半径的比例，不是像素：0.3 表示高斯的标准差 = 半径的 0.3 倍，过渡带正好落在半径以内。
    # 蒙版在外扩后的边界上是 0.5；默认外扩 16、半径 24 时，旧衣服的边缘上已经是 0.99，不会透出旧衣服的轮廓
    node(n, "7", "ImageBlur", "边缘羽化", image=["6", 0], blur_radius=o.feather, sigma=0.3)
    node(n, "25", "MaskToImage", "蒙版转图片", mask=["7", 0])
    # 输出都用 PreviewImage：图片先落在 ComfyUI 的临时目录，取回来存进本程序的 outputs，ComfyUI 的 output 里不留副本
    node(n, "29", "PreviewImage", "蒙版", images=["25", 0])
    node(n, "30", "ImageScale", "缩小蒙版（算覆盖率用）", image=["25", 0], upscale_method="area", width=64, height=64,
         crop="disabled")
    node(n, "31", "PreviewImage", "覆盖率", images=["30", 0])


def model_nodes(n, model, text, guidance, title):
    """加载扩散模型、文本编码器和 VAE，把文字编码成条件。返回正面条件的引用（负面条件是节点 14）。"""
    node(n, "8", "UNETLoader", f"加载 {model['name']}", unet_name=model["unet"], weight_dtype=model["weight_dtype"])
    encoders = model["text_encoders"]
    if len(encoders) == 2:
        node(n, "9", "DualCLIPLoader", "加载文本编码器", clip_name1=encoders[0], clip_name2=encoders[1],
             type=model["clip_type"], device="default")
    else:
        node(n, "9", "CLIPLoader", "加载文本编码器", clip_name=encoders[0], type=model["clip_type"], device="default")
    node(n, "10", "VAELoader", "加载 VAE", vae_name=model["vae"])
    node(n, "12", "CLIPTextEncode", title, clip=["9", 0], text=text)
    node(n, "14", "ConditioningZeroOut", "空负面条件（cfg=1 用不到）", conditioning=["12", 0])
    if not guidance:
        return ["12", 0]
    node(n, "13", "FluxGuidance", "引导强度", conditioning=["12", 0], guidance=guidance)
    return ["13", 0]


def output_nodes(n, result, with_mask):
    """存结果，再拼一张对比图：原图 | 蒙版 | 结果。"""
    stitch = dict(direction="right", match_image_size=True, spacing_width=16, spacing_color="white")
    node(n, "24", "PreviewImage", "结果", images=result)
    left = ["2", 0]
    if with_mask:
        node(n, "26", "ImageStitch", "拼接：原图 | 蒙版", image1=left, image2=["25", 0], **stitch)
        left = ["26", 0]
    node(n, "27", "ImageStitch", "拼接：... | 结果", image1=left, image2=result, **stitch)
    node(n, "28", "PreviewImage", "对比图", images=["27", 0])


def fill_nodes(image, model, o, seed, steps, guidance, refine):
    """局部重绘类模型的完整工作流，做法和 ComfyUI 官方蓝图 Image Inpainting (Flux.1 Fill Dev) 一致。"""
    n, mask = input_nodes(image, model, o)
    mask_nodes(n, mask, o)
    positive = model_nodes(n, model, o.prompt, guidance, "新衣服的描述")
    node(n, "11", "DifferentialDiffusion", "软蒙版逐像素过渡", model=["8", 0], strength=1.0)
    node(n, "15", "InpaintModelConditioning", "重绘条件", positive=positive, negative=["14", 0], vae=["10", 0],
         pixels=["2", 0], mask=["7", 0], noise_mask=True)
    sampling = dict(model=["11", 0], seed=seed, steps=steps, cfg=1.0, sampler_name=model["sampler"],
                    scheduler=model["scheduler"], positive=["15", 0], negative=["15", 1])
    node(n, "16", "KSampler", "重绘采样", latent_image=["15", 2], denoise=1.0, **sampling)
    latent = ["16", 0]
    if refine > 0:
        # 细节修复：在潜空间里接着低强度重绘一遍。KSampler 输出的 latent 带着蒙版，所以仍然只改衣服区域
        node(n, "21", "KSampler", "低强度重绘补细节", latent_image=latent, denoise=refine, **sampling)
        latent = ["21", 0]
    # 分块解码：大模型采样完后显存几乎被权重占满，整张解码会让 Windows 把显存溢出到内存，慢几十倍
    node(n, "22", "VAEDecodeTiled", "分块解码", samples=latent, vae=["10", 0], tile_size=512, overlap=64,
         temporal_size=64, temporal_overlap=8)
    node(n, "23", "ImageCompositeMasked", "按蒙版贴回原图（原分辨率）", destination=["1", 0], source=["22", 0], x=0, y=0,
         resize_source=True, mask=["7", 0])
    output_nodes(n, ["23", 0], with_mask=True)
    return n


def edit_nodes(image, model, o, seed, steps, guidance):
    """指令编辑类模型的完整工作流，节点和参数取自官方模板 image_flux3_klein_distilled_image_edit。"""
    n, old_mask = input_nodes(image, model, o)
    positive = model_nodes(n, model, instruction(o), guidance, "修改指令")
    # 照片编码成参考 latent 挂到正、负条件上。照片已经缩成 16 的倍数，所以这里不再缩放，结果图和它逐像素对齐
    node(n, "15", "ReferenceMultiLatent", "照片作为参考图", positive=positive, negative=["14", 0], vae=["10", 0],
         resolution="keep resolution", **{"images.image0": ["2", 0]})
    node(n, "16", "KSampler", "采样", model=["8", 0], seed=seed, steps=steps, cfg=1.0, sampler_name=model["sampler"],
         scheduler=model["scheduler"], positive=["15", 0], negative=["15", 1], latent_image=["15", 2], denoise=1.0)
    node(n, "22", "VAEDecode", "解码", samples=["16", 0], vae=["10", 0])
    paste_nodes(n, old_mask, o)
    return n


def paste_nodes(n, old_mask, o):
    """整图重新生成的模型共用的收尾。节点 22 是模型生成的整张图，要和节点 2（缩放后的照片）一样大。
    贴回原图时只取衣服那一块，其余像素用原图的；不贴回就原样输出。"""
    if not o.paste_back:
        output_nodes(n, ["22", 0], with_mask=False)
        return
    # 新衣服可能比旧的长、比旧的宽，所以在结果图上再识别一次（按衣物名和新衣服的描述各找一遍），和旧衣服的蒙版取并集
    described = re.sub(r"[,，:：()（）]", " ", o.prompt).strip()
    new_mask = detect(n, 50, ["22", 0], f"{o.target}, {described}", o.threshold, "结果图里的新衣服")
    node(n, "52", "MaskComposite", "合并：旧衣服 + 新衣服", destination=old_mask, source=new_mask, x=0, y=0, operation="or")
    mask_nodes(n, ["52", 0], o)
    node(n, "23", "ImageCompositeMasked", "按蒙版贴回原图（原分辨率）", destination=["1", 0], source=["22", 0], x=0, y=0,
         resize_source=True, mask=["7", 0])
    output_nodes(n, ["23", 0], with_mask=True)


def build_nodes(image, model, o, seed):
    """一次换装的完整工作流。导出工作流时也用它。"""
    steps = o.steps or model["steps"]
    guidance = model["guidance"] if o.guidance is None else o.guidance
    if model["kind"] == "edit":
        return edit_nodes(image, model, o, seed, steps, guidance)
    return fill_nodes(image, model, o, seed, steps, guidance, model["refine"] if o.refine is None else o.refine)


# ---------- 读 PNG（不依赖 Pillow） ----------

def _png_chunks(data):
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise SwapError("ComfyUI 返回的不是 PNG 图片")
    pos = 8
    while pos < len(data):
        length, kind = struct.unpack(">I4s", data[pos:pos + 8])
        yield kind, data[pos + 8:pos + 8 + length]
        pos += 12 + length


def png_size(data):
    return struct.unpack(">II", next(_png_chunks(data))[1][:8])


def png_mean(data):
    """8 位、非隔行 PNG 第一个通道的平均亮度（0–1）。只用来读 ComfyUI 存出来的 64×64 蒙版小图。"""
    header, packed = None, b""
    for kind, chunk in _png_chunks(data):
        if kind == b"IHDR":
            header = struct.unpack(">IIBBBBB", chunk)
        elif kind == b"IDAT":
            packed += chunk
    width, height, depth, color, _, _, interlace = header
    if depth != 8 or interlace or color not in (0, 2, 4, 6):
        raise SwapError("读不了这种格式的 PNG 蒙版")
    step = {0: 1, 2: 3, 4: 2, 6: 4}[color]  # 每个像素几个字节
    stride = width * step
    raw = zlib.decompress(packed)
    total, prev = 0, bytearray(stride)
    for y in range(height):
        start = y * (stride + 1)
        kind, line = raw[start], bytearray(raw[start + 1:start + 1 + stride])
        for i in range(stride if kind else 0):  # 还原 PNG 的逐行预测：1 左、2 上、3 左和上的平均、4 Paeth
            a = line[i - step] if i >= step else 0
            b = prev[i]
            c = prev[i - step] if i >= step else 0
            if kind == 1:
                guess = a
            elif kind == 2:
                guess = b
            elif kind == 3:
                guess = (a + b) // 2
            else:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                guess = a if pa <= pb and pa <= pc else b if pb <= pc else c
            line[i] = (line[i] + guess) & 255
        total += sum(line[::step])
        prev = line
    return total / (255 * width * height)


# ---------- 处理一张图 ----------

def slug(text, words=4):
    return "-".join(re.findall(r"[a-z0-9]+", text.lower())[:words]) or "x"


def swap_one(path, model, o, seed, out_dir, on_mask=None):
    """处理一张图：先只跑识别，找到衣物后再重绘。
    返回 {"mask", "result", "compare", "coverage"}；没用到蒙版、没识别到衣物或只看蒙版时，对应的项是 None。"""
    stem = f"{path.stem}_{model['id']}_{slug(o.target, 3)}" + (f"_{slug(o.prompt)}" if o.prompt and not o.mask_only else "")
    out = {"mask": None, "result": None, "compare": None, "coverage": None}
    image = client.upload_image(path)

    def save_mask(outputs):
        out["mask"] = out_dir / f"{stem}_mask.png"
        out["mask"].write_bytes(client.fetch_bytes(outputs["29"]["images"][0]))
        out["coverage"] = png_mean(client.fetch_bytes(outputs["31"]["images"][0]))

    # 第一段：只跑识别，先确认找到了衣物（指令编辑不贴回原图时用不到蒙版，跳过这一段）
    if model["kind"] == "fill" or o.paste_back or o.mask_only:
        nodes, mask = input_nodes(image, model, o)
        mask_nodes(nodes, mask, o)
        save_mask(client.run(nodes, "识别衣物"))
        if on_mask:
            on_mask(out)
        if out["coverage"] == 0 or o.mask_only:
            return out

    # 第二段：重绘（识别部分命中 ComfyUI 的缓存，不会重复计算）
    outputs = client.run(build_nodes(image, model, o, seed), f"{model['name']} 换装")
    if model["kind"] == "edit" and o.paste_back:
        save_mask(outputs)  # 换成合并了新衣服之后的蒙版
    for nid, key in (("24", "result"), ("28", "compare")):
        out[key] = out_dir / f"{stem}_{key}.png"
        out[key].write_bytes(client.fetch_bytes(outputs[nid]["images"][0]))
    return out
