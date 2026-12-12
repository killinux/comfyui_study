"""全自动换装流水线（ComfyUI 原生节点：SAM3 + FLUX.1 Fill）

  ① 输入：缩放到约 1MP 的工作分辨率
  ② 识别：SAM3 按英文词（如 t-shirt）自动找到衣物，输出蒙版
  ③ 羽化：蒙版向外扩展，再高斯模糊，让新旧边缘过渡自然
  ④ 重绘：FLUX.1 Fill 在蒙版内按描述画出新衣服
  ⑤ 细节修复：在潜空间里低强度再重绘一遍补细节，分块解码，最后按羽化蒙版贴回原图（原分辨率，蒙版外像素不变）

在 E:\\code\\othercode\\comfyui_study 下运行：
  .venv\\Scripts\\python.exe clothes_swap.py 图片或文件夹 ... --target t-shirt --prompt "a red plaid flannel shirt"
  .venv\\Scripts\\python.exe clothes_swap.py 照片目录 --target jacket --prompt "a beige trench coat" --out 结果目录
  .venv\\Scripts\\python.exe clothes_swap.py person.png --target jeans --mask-only     只看识别出的蒙版，调参用
  .venv\\Scripts\\python.exe clothes_swap.py --make-sample person.png                  用 FLUX Fill 生成虚构人物测试图
  .venv\\Scripts\\python.exe clothes_swap.py person.png --target t-shirt --prompt "..." --export-workflow workflows\\clothes_swap
                                                                                      导出工作流，拖进网页查看

ComfyUI 没在运行时会自动在后台启动，跑完自动关闭。--target 和 --prompt 请用英文。
"""
import argparse
import ctypes
import hashlib
import json
import random
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
COMFY_DIR = ROOT / "ComfyUI"
VENV_PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
SERVER = "http://127.0.0.1:8188"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # 只连本机，不走代理

SAM3_MODEL = "sam3.1_multiplex_fp16.safetensors"
FILL_MODEL = "flux1-fill-dev.safetensors"
CLIP_L = "clip_l.safetensors"
T5 = "t5xxl_fp16.safetensors"
FLUX_VAE = "ae.safetensors"
REQUIRED_MODELS = [  # (加载节点, 参数, 文件, fetch_model.py 的参数)
    ("CheckpointLoaderSimple", "ckpt_name", SAM3_MODEL, "Comfy-Org/sam3.1 checkpoints/sam3.1_multiplex_fp16.safetensors checkpoints"),
    ("UNETLoader", "unet_name", FILL_MODEL, "Comfy-Org/flux1-dev split_files/diffusion_models/flux1-fill-dev.safetensors diffusion_models"),
    ("DualCLIPLoader", "clip_name1", CLIP_L, "comfyanonymous/flux_text_encoders clip_l.safetensors text_encoders"),
    ("DualCLIPLoader", "clip_name1", T5, "comfyanonymous/flux_text_encoders t5xxl_fp16.safetensors text_encoders"),
    ("VAELoader", "vae_name", FLUX_VAE, "Comfy-Org/Lumina_Image_2.0_Repackaged split_files/vae/ae.safetensors vae"),
]
SAMPLE_PROMPT = ("full body photo of a young man standing on a quiet city sidewalk, wearing a plain white t-shirt, "
                 "blue jeans and white sneakers, natural daylight, realistic photo, 35mm")

# 网页里打开工作流时的布局：节点 id -> (分组, x, y, 宽, 高)
LAYOUT = {
    "1": ("input", 0, 0, 320, 380), "2": ("input", 0, 420, 320, 130),
    "3": ("detect", 400, 0, 340, 100), "4": ("detect", 400, 140, 340, 150), "5": ("detect", 400, 330, 340, 190),
    "6": ("feather", 820, 0, 300, 100), "7": ("feather", 820, 140, 300, 110),
    "8": ("fill", 1200, 0, 340, 100), "9": ("fill", 1200, 140, 340, 150), "10": ("fill", 1200, 330, 340, 70),
    "11": ("fill", 1200, 440, 340, 80), "12": ("fill", 1580, 0, 380, 180), "13": ("fill", 1580, 220, 380, 80),
    "14": ("fill", 1580, 340, 380, 50), "15": ("fill", 1580, 430, 380, 160), "16": ("fill", 2000, 0, 320, 280),
    "21": ("refine", 2400, 0, 320, 280), "22": ("refine", 2400, 320, 320, 180), "23": ("refine", 2760, 0, 320, 160),
    "24": ("output", 3160, 0, 420, 460), "25": ("output", 3160, 500, 300, 60), "26": ("output", 3160, 600, 300, 160),
    "27": ("output", 3160, 800, 300, 160), "28": ("output", 3620, 0, 560, 460), "29": ("output", 3620, 500, 300, 300),
}
GROUPS = {
    "input": ("① 输入", "#3f789e"),
    "detect": ("② SAM3 自动识别衣物", "#8A8"),
    "feather": ("③ 蒙版外扩 + 羽化", "#b58b2a"),
    "fill": ("④ FLUX.1 Fill 局部重绘", "#a1309b"),
    "refine": ("⑤ 细节修复：低强度再重绘 + 分块解码 + 贴回原图", "#b06634"),
    "output": ("⑥ 输出：结果 / 对比图 / 蒙版", "#444"),
}
WIDGET_TYPES = {"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"}


def layout(nid):
    """节点在网页里的位置。追加识别的节点（id 从 40 开始）依次排在“SAM3 识别”下面。"""
    return LAYOUT.get(nid) or ("detect", 400, 560 + (int(nid) - 40) * 175, 340, 150)
# 换装处理的是真人照片：只拦裸露、脱衣、透视和内衣这几类（会被用来生成未经同意的裸露图像），其他描述都放行
BLOCKED_PROMPT = re.compile(
    r"\b(nude|nudity|naked|nsfw|topless|bottomless|undress\w*|unclothed|lingerie|underwear|bras?|panties|thong|"
    r"see[- ]?through|sheer|transparent|no clothes|without clothes|remov\w*[\w\s]{0,20}cloth\w*)\b"
    r"|裸|内衣|透明|透视|情趣|走光|脱衣", re.IGNORECASE)


class SwapError(Exception):
    """流水线里可以预料的错误（缺模型、识别不到、ComfyUI 报错等），消息直接给用户看。"""


def check_prompt(text):
    if text and BLOCKED_PROMPT.search(text):
        raise SwapError("这个描述涉及裸露、脱衣、透视或内衣，换装流水线不处理这类请求")


# ---------- 和 ComfyUI 通信 ----------

def api(path, payload=None, timeout=120):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(SERVER + path, data=data, headers={"Content-Type": "application/json"})
    with _opener.open(req, timeout=timeout) as r:
        return json.loads(r.read())


def server_up():
    """端口能连上就算在运行：内存紧张时 ComfyUI 可能要过好一会儿才回应 HTTP 请求。"""
    try:
        socket.create_connection(("127.0.0.1", 8188), timeout=3).close()
        return True
    except OSError:
        return False


def start_server():
    log_path = COMFY_DIR / "user" / "clothes_swap_server.log"
    log_path.parent.mkdir(exist_ok=True)
    print(f"ComfyUI 没在运行，正在后台启动（日志：{log_path}）...", flush=True)
    # 有控制台窗口时让 ComfyUI 共用它：关掉窗口它也跟着退出，不会留在后台占内存；没有窗口时也不弹出新窗口
    flags = 0 if ctypes.windll.kernel32.GetConsoleWindow() else subprocess.CREATE_NO_WINDOW
    proc = subprocess.Popen([str(VENV_PYTHON), "main.py"], cwd=COMFY_DIR, stdout=open(log_path, "wb"),
                            stderr=subprocess.STDOUT, creationflags=flags)
    deadline = time.time() + 300
    while True:
        if proc.poll() is not None or time.time() > deadline:
            stop_server(proc)
            raise SwapError(f"ComfyUI 启动失败，请看日志 {log_path}")
        if server_up():
            try:
                api("/system_stats", timeout=30)
                return proc
            except OSError:
                pass
        time.sleep(1)


def stop_server(proc):
    # venv 里的 python.exe 会再启动一个真正的解释器子进程，所以要连同进程树一起结束
    subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)


def upload_image(path):
    """把图片传进 ComfyUI/input，返回 LoadImage 用的文件名（按内容命名，同一张图不会重复上传）。"""
    data = path.read_bytes()
    name = f"cs_{hashlib.sha1(data).hexdigest()[:12]}{path.suffix.lower()}"
    boundary = uuid.uuid4().hex
    body = (f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\n'
            f"Content-Type: application/octet-stream\r\n\r\n").encode() + data + (
            f'\r\n--{boundary}\r\nContent-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n'
            f"--{boundary}--\r\n").encode()
    req = urllib.request.Request(SERVER + "/upload/image", data=body,
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with _opener.open(req, timeout=60) as r:
        info = json.loads(r.read())
    return f"{info['subfolder']}/{info['name']}" if info.get("subfolder") else info["name"]


def fetch_output(img, dest):
    query = urllib.parse.urlencode({"filename": img["filename"], "subfolder": img.get("subfolder", ""),
                                    "type": img.get("type", "output")})
    with _opener.open(f"{SERVER}/view?{query}", timeout=300) as r:
        dest.write_bytes(r.read())


def run(nodes, label, workflow=None):
    """提交工作流并等它跑完，返回各输出节点的结果。"""
    payload = {"prompt": nodes}
    if workflow:  # 写进输出 PNG，把结果图拖回网页就能还原整个工作流
        payload["extra_data"] = {"extra_pnginfo": {"workflow": workflow}}
    try:
        prompt_id = api("/prompt", payload)["prompt_id"]
    except urllib.error.HTTPError as e:
        raise SwapError("ComfyUI 拒绝了这个工作流：\n" + e.read().decode("utf-8", "replace"))
    start = last = time.time()
    while True:
        try:
            entry = api(f"/history/{prompt_id}").get(prompt_id)
        except OSError:
            if not server_up():
                raise SwapError(f"ComfyUI 意外退出了（{label}）")
            entry = None  # 一时没回应（比如内存紧张），继续等
        status = (entry or {}).get("status", {})
        if status.get("status_str") == "error":
            err = next((m[1] for m in status.get("messages", []) if m[0] == "execution_error"), {})
            raise SwapError(f"ComfyUI 执行出错（{label}，节点 {err.get('node_type')}）：{err.get('exception_message')}")
        if status.get("completed"):
            break
        if time.time() - last >= 15:
            print(f"    {label}：已运行 {time.time() - start:.0f}s ...", flush=True)
            last = time.time()
        time.sleep(0.5)
    print(f"    {label}：完成，用时 {time.time() - start:.1f}s", flush=True)
    return entry["outputs"]


# ---------- 工作流 ----------

def node(nodes, nid, class_type, title, **inputs):
    nodes[nid] = {"class_type": class_type, "inputs": inputs, "_meta": {"title": title}}


def add_flux(nodes, prompt, guidance, fp8):
    """FLUX.1 Fill 的加载器和文本条件（节点 8-14），与官方蓝图 Image Inpainting (Flux.1 Fill Dev) 一致。"""
    node(nodes, "8", "UNETLoader", "加载 FLUX.1 Fill", unet_name=FILL_MODEL, weight_dtype="fp8_e4m3fn" if fp8 else "default")
    node(nodes, "9", "DualCLIPLoader", "加载文本编码器", clip_name1=CLIP_L, clip_name2=T5, type="flux", device="default")
    node(nodes, "10", "VAELoader", "加载 VAE", vae_name=FLUX_VAE)
    node(nodes, "11", "DifferentialDiffusion", "软蒙版逐像素过渡", model=["8", 0], strength=1.0)
    node(nodes, "12", "CLIPTextEncode", "新衣服描述（英文）", clip=["9", 0], text=prompt)
    node(nodes, "13", "FluxGuidance", "引导强度", conditioning=["12", 0], guidance=guidance)
    node(nodes, "14", "ConditioningZeroOut", "空负面条件（cfg=1 用不到）", conditioning=["12", 0])


def build_nodes(image, a, seed):
    n = {}
    node(n, "1", "LoadImage", "输入图片", image=image)
    node(n, "2", "ImageScaleToTotalPixels", "缩放到工作分辨率", image=["1", 0], upscale_method="lanczos",
         megapixels=a.megapixels, resolution_steps=16)
    targets = [t.strip() for t in a.target.split(",") if t.strip()]
    if not targets:
        raise SwapError("请填写要换的衣物")
    node(n, "3", "CheckpointLoaderSimple", "加载 SAM3", ckpt_name=SAM3_MODEL)
    node(n, "4", "CLIPTextEncode", "要换的衣物（英文）", clip=["3", 1], text=targets[0])
    node(n, "5", "SAM3_Detect", "SAM3 识别", model=["3", 0], image=["2", 0], conditioning=["4", 0],
         threshold=a.threshold, refine_iterations=2, individual_masks=False)
    mask = ["5", 0]
    # 多个目标（如 "t-shirt, arm"）分别识别再合并蒙版：换长袖、长裙时把手臂、腿也算进去，新衣服才有地方画
    for i, extra in enumerate(targets[1:]):
        base = 40 + 3 * i
        node(n, str(base), "CLIPTextEncode", f"追加识别：{extra}", clip=["3", 1], text=extra)
        node(n, str(base + 1), "SAM3_Detect", f"SAM3 识别：{extra}", model=["3", 0], image=["2", 0],
             conditioning=[str(base), 0], threshold=a.threshold, refine_iterations=2, individual_masks=False)
        node(n, str(base + 2), "MaskComposite", "合并蒙版", destination=mask, source=[str(base + 1), 0],
             x=0, y=0, operation="add")
        mask = [str(base + 2), 0]
    node(n, "6", "GrowMask", "蒙版外扩", mask=mask, expand=a.grow, tapered_corners=True)
    node(n, "7", "ImageBlur", "边缘羽化", image=["6", 0], blur_radius=a.feather, sigma=max(0.1, min(10.0, round(a.feather / 3, 1))))
    add_flux(n, a.prompt or "", a.guidance, a.fp8)
    node(n, "15", "InpaintModelConditioning", "重绘条件", positive=["13", 0], negative=["14", 0], vae=["10", 0],
         pixels=["2", 0], mask=["7", 0], noise_mask=True)
    node(n, "16", "KSampler", "重绘采样", model=["11", 0], seed=seed, steps=a.steps, cfg=1.0, sampler_name="euler",
         scheduler="normal", positive=["15", 0], negative=["15", 1], latent_image=["15", 2], denoise=1.0)
    latent = ["16", 0]
    if a.refine_denoise > 0:
        # 细节修复：在潜空间里接着低强度重绘一遍。KSampler 输出的 latent 带着蒙版，所以仍然只改衣服区域
        node(n, "21", "KSampler", "低强度重绘补细节", model=["11", 0], seed=seed, steps=a.steps, cfg=1.0,
             sampler_name="euler", scheduler="normal", positive=["15", 0], negative=["15", 1],
             latent_image=["16", 0], denoise=a.refine_denoise)
        latent = ["21", 0]
    # 分块解码：FLUX 采样完后显存几乎被它的权重占满，整张解码会让 Windows 把显存溢出到内存，慢几十倍
    node(n, "22", "VAEDecodeTiled", "分块解码", samples=latent, vae=["10", 0], tile_size=512, overlap=64,
         temporal_size=64, temporal_overlap=8)
    node(n, "23", "ImageCompositeMasked", "按蒙版贴回原图（原分辨率）", destination=["1", 0], source=["22", 0], x=0, y=0,
         resize_source=True, mask=["7", 0])
    node(n, "24", "SaveImage", "结果", images=["23", 0], filename_prefix="clothes_swap/result")
    node(n, "25", "MaskToImage", "蒙版转图片", mask=["7", 0])
    node(n, "26", "ImageStitch", "拼接：原图 | 蒙版", image1=["2", 0], direction="right", match_image_size=True,
         spacing_width=16, spacing_color="white", image2=["25", 0])
    node(n, "27", "ImageStitch", "拼接：... | 结果", image1=["26", 0], direction="right", match_image_size=True,
         spacing_width=16, spacing_color="white", image2=["23", 0])
    node(n, "28", "SaveImage", "对比图", images=["27", 0], filename_prefix="clothes_swap/compare")
    node(n, "29", "SaveImage", "蒙版", images=["25", 0], filename_prefix="clothes_swap/mask")
    return n


def upstream(nodes, target):
    """target 节点及它依赖的全部节点（用于只跑识别那一段）。"""
    keep, todo = set(), [target]
    while todo:
        nid = todo.pop()
        if nid not in keep:
            keep.add(nid)
            todo += [v[0] for v in nodes[nid]["inputs"].values() if isinstance(v, list)]
    return {k: v for k, v in nodes.items() if k in keep}


def to_ui_workflow(nodes, info):
    """把 API 格式转成网页用的工作流格式（带分组和布局），控件顺序取自 /object_info。"""
    def out_type(nid, slot):
        t = info[nodes[nid]["class_type"]]["output"][slot]
        if t.startswith("COMFY_MATCHTYPE"):  # 输出类型跟随输入，如 ImageBlur 输入 MASK 就输出 MASK
            t = out_type(*next(v for v in nodes[nid]["inputs"].values() if isinstance(v, list)))
        return t

    links, out_links, ui_nodes = [], {}, []
    for order, (nid, nd) in enumerate(nodes.items()):
        d = info[nd["class_type"]]
        specs = {**d["input"].get("required", {}), **d["input"].get("optional", {})}
        inputs, widgets = [], []
        for name in d["input_order"].get("required", []) + d["input_order"].get("optional", []):
            spec, val = specs[name], nd["inputs"].get(name)
            opts = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
            if (isinstance(spec[0], list) or spec[0] in WIDGET_TYPES) and not opts.get("forceInput"):
                widgets.append(val)
                if opts.get("control_after_generate"):
                    widgets.append("fixed")
                if opts.get("image_upload"):
                    widgets.append("image")
            elif isinstance(val, list):
                link = [len(links) + 1, int(val[0]), val[1], int(nid), len(inputs), out_type(*val)]
                links.append(link)
                out_links.setdefault((val[0], val[1]), []).append(link[0])
                inputs.append({"name": name, "type": link[5], "link": link[0]})
            else:
                inputs.append({"name": name, "type": spec[0], "link": None})
        _, x, y, w, h = layout(nid)
        ui_nodes.append({"id": int(nid), "type": nd["class_type"], "title": nd["_meta"]["title"], "pos": [x, y],
                         "size": [w, h], "flags": {}, "order": order, "mode": 0, "inputs": inputs,
                         "properties": {"Node name for S&R": nd["class_type"]}, "widgets_values": widgets})
    for un in ui_nodes:
        d, nid = info[un["type"]], str(un["id"])
        un["outputs"] = [{"name": name, "type": out_type(nid, i), "links": out_links.get((nid, i))}
                         for i, name in enumerate(d["output_name"])]
    groups = []
    for key, (title, color) in GROUPS.items():
        boxes = [layout(nid)[1:] for nid in nodes if layout(nid)[0] == key]
        if boxes:
            x0, y0 = min(b[0] for b in boxes) - 20, min(b[1] for b in boxes) - 80
            x1, y1 = max(b[0] + b[2] for b in boxes) + 20, max(b[1] + b[3] for b in boxes) + 20
            groups.append({"title": title, "bounding": [x0, y0, x1 - x0, y1 - y0], "color": color, "font_size": 24})
    return {"id": str(uuid.uuid4()), "revision": 0, "last_node_id": max(int(k) for k in nodes),
            "last_link_id": len(links), "nodes": ui_nodes, "links": links, "groups": groups, "config": {},
            "extra": {"ds": {"scale": 0.45, "offset": [60, 160]}}, "version": 0.4}


# ---------- 主流程 ----------

def combo_options(info, node_type, name):
    spec = {**info[node_type]["input"]["required"], **info[node_type]["input"].get("optional", {})}[name]
    return spec[0] if isinstance(spec[0], list) else spec[1].get("options", [])


def check_models(info):
    missing = [cmd for node_type, name, f, cmd in REQUIRED_MODELS if f not in combo_options(info, node_type, name)]
    if missing:
        raise SwapError("缺少模型文件，请先运行：\n" + "\n".join(f"  .venv\\Scripts\\python.exe fetch_model.py {c}" for c in missing))


def slug(text, words=4):
    return "-".join(re.findall(r"[a-z0-9]+", text.lower())[:words]) or "x"


def collect_images(paths):
    found = []
    for p in map(Path, paths):
        if p.is_dir():
            found += sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS)
        elif p.is_file():
            found.append(p)
        else:
            sys.exit(f"找不到 {p}")
    return found


def mask_coverage(path):
    hist = Image.open(path).convert("L").histogram()
    return sum(hist[128:]) / sum(hist)


def swap_one(path, a, seed, out_dir, info, on_mask=None):
    """处理一张图：先只跑识别，找到衣物后再重绘 + 细节修复。
    返回 {"mask", "result", "compare", "coverage"}；没识别到衣物或只看蒙版时，result 和 compare 为 None。"""
    if not a.mask_only:
        check_prompt(a.prompt)
    stem = f"{path.stem}_{slug(a.target, 3)}" + (f"_{slug(a.prompt)}" if a.prompt and not a.mask_only else "")
    nodes = build_nodes(upload_image(path), a, seed)
    out = {"mask": out_dir / f"{stem}_mask.png", "result": None, "compare": None}

    # 第一段：只跑识别，先确认找到了衣物
    fetch_output(run(upstream(nodes, "29"), "识别衣物")["29"]["images"][0], out["mask"])
    out["coverage"] = mask_coverage(out["mask"])
    if on_mask:
        on_mask(out)
    if out["coverage"] == 0 or a.mask_only:
        return out

    # 第二段：重绘 + 细节修复（识别部分命中缓存，不会重复计算）
    outputs = run(nodes, "重绘 + 细节修复", to_ui_workflow(nodes, info))
    for nid, key in (("24", "result"), ("28", "compare")):
        out[key] = out_dir / f"{stem}_{key}.png"
        fetch_output(outputs[nid]["images"][0], out[key])
    return out


def make_sample(a, info):
    dest = Path(a.make_sample)
    dest.parent.mkdir(parents=True, exist_ok=True)
    seed = a.seed if a.seed is not None else random.randrange(2**32)
    prompt = a.prompt or SAMPLE_PROMPT
    check_prompt(prompt)
    n = {}
    node(n, "1", "EmptyImage", "灰色画布", width=832, height=1216, batch_size=1, color=0x808080)
    node(n, "2", "SolidMask", "整张都重绘", value=1.0, width=832, height=1216)
    add_flux(n, prompt, a.guidance, a.fp8)
    node(n, "15", "InpaintModelConditioning", "条件", positive=["13", 0], negative=["14", 0], vae=["10", 0],
         pixels=["1", 0], mask=["2", 0], noise_mask=False)
    node(n, "16", "KSampler", "采样", model=["8", 0], seed=seed, steps=28, cfg=1.0, sampler_name="euler",
         scheduler="normal", positive=["15", 0], negative=["15", 1], latent_image=["15", 2], denoise=1.0)
    node(n, "17", "VAEDecode", "解码", samples=["16", 0], vae=["10", 0])
    node(n, "18", "SaveImage", "测试人物", images=["17", 0], filename_prefix="clothes_swap/sample")
    print(f"生成测试人物（seed {seed}）...")
    fetch_output(run(n, "生成")["18"]["images"][0], dest)
    print(f"已保存：{dest}")


def main():
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="*", help="图片文件或文件夹")
    ap.add_argument("--target", default="clothes",
                    help="要换掉的衣物（英文）：shirt / t-shirt / jacket / dress / jeans ...；多个用逗号分隔，"
                         "如 't-shirt, arm'（换长袖时把手臂也算进去）")
    ap.add_argument("--prompt", help="新衣服的描述（英文），如 'a red plaid flannel shirt'")
    ap.add_argument("--out", help="结果保存目录，默认 outputs\\clothes_swap")
    ap.add_argument("--seed", type=int, help="不填则每张图随机")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--guidance", type=float, default=30.0, help="FLUX Fill 引导强度，官方蓝图用 30")
    ap.add_argument("--megapixels", type=float, default=1.0, help="工作分辨率（百万像素）")
    ap.add_argument("--threshold", type=float, default=0.5, help="SAM3 识别阈值，识别不到时调低")
    ap.add_argument("--grow", type=int, default=16, help="蒙版外扩像素，新衣服比旧衣服宽大时调大")
    ap.add_argument("--feather", type=int, default=24, choices=range(1, 32), metavar="1-31", help="羽化半径")
    ap.add_argument("--refine-denoise", type=float, default=0.35, help="细节修复强度，0 表示跳过")
    ap.add_argument("--fp8", action="store_true", help="以 fp8 加载 FLUX Fill：更快、更省显存，画质略降")
    ap.add_argument("--mask-only", action="store_true", help="只输出识别出的蒙版，用来调 --target / --threshold")
    ap.add_argument("--make-sample", metavar="PNG", help="用 FLUX Fill 生成一张虚构人物测试图")
    ap.add_argument("--export-workflow", metavar="PATH", help="导出 PATH.json（网页格式）和 PATH_api.json（API 格式）")
    a = ap.parse_args()
    if not (a.inputs or a.make_sample):
        ap.error("请给出图片/文件夹，或使用 --make-sample")
    if a.inputs and not (a.prompt or a.mask_only):
        ap.error("请用 --prompt 描述新衣服（只看蒙版时用 --mask-only）")

    def report_mask(out):
        if out["coverage"] == 0:
            print(f"    没有识别到 '{a.target}'，跳过。换个说法（shirt / t-shirt / jacket / clothes）或调低 --threshold")
        else:
            print(f"    蒙版覆盖画面 {out['coverage']:.1%}：{out['mask']}", flush=True)

    proc = None
    try:
        if not a.mask_only:
            check_prompt(a.prompt)
        proc = None if server_up() else start_server()
        info = api("/object_info", timeout=120)
        check_models(info)
        if a.make_sample:
            make_sample(a, info)
        images = collect_images(a.inputs)
        out_dir = Path(a.out) if a.out else ROOT / "outputs" / "clothes_swap"
        out_dir.mkdir(parents=True, exist_ok=True)
        for i, path in enumerate(images, 1):
            seed = a.seed if a.seed is not None else random.randrange(2**32)
            print(f"[{i}/{len(images)}] {path.name}  target={a.target!r}  seed={seed}", flush=True)
            if a.export_workflow:
                nodes = build_nodes(upload_image(path), a, seed)
                base = Path(a.export_workflow)
                base.parent.mkdir(parents=True, exist_ok=True)
                base.with_name(base.name + ".json").write_text(
                    json.dumps(to_ui_workflow(nodes, info), ensure_ascii=False, indent=1), encoding="utf-8")
                base.with_name(base.name + "_api.json").write_text(json.dumps(nodes, ensure_ascii=False, indent=1), encoding="utf-8")
                print(f"    已导出工作流：{base}.json / {base}_api.json")
            out = swap_one(path, a, seed, out_dir, info, on_mask=report_mask)
            for key in ("result", "compare"):
                if out[key]:
                    print(f"    已保存：{out[key]}")
    except SwapError as e:
        sys.exit(str(e))
    finally:
        if proc:
            stop_server(proc)


if __name__ == "__main__":
    main()
