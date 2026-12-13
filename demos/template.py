"""新建 Demo 的模板：照片（加一句可选的描述）→ ComfyUI 工作流 → 结果图，带排队、进度、对比和下载。

它本身能直接跑：工作流只用了 ComfyUI 自带的“模糊”节点，不需要下载模型，用来确认整条链路是通的。
新建 Demo 的步骤（下面用 mydemo 代表你的名字，只用小写字母、数字和下划线）：

  1. 复制两个文件：
       copy demos\\template.py       demos\\mydemo.py
       copy demos\\web\\template.html demos\\web\\mydemo.html
  2. 在 mydemo.py 里：
       - 把 NAME 改成 "mydemo"（它决定网址 /mydemo/、结果目录 outputs\\mydemo_demo\\ 和页面文件名）
       - REQUIRED 里列出要用的模型文件，缺了会在网页上提示怎么下载
       - 把 build_nodes() 换成你的工作流。最省事的办法：在 ComfyUI 界面（run_comfyui.bat）里把官方模板跑通，
         用菜单 Workflow → Export (API) 导出，照着导出的 JSON 一个节点一个节点地写 cs.node(...)。
         拿不准某个节点的输入名，打开 http://127.0.0.1:8188/object_info/<节点类名> 查。
       - 表单里有新的字段，就在 create_job() 里读取、检查范围，放进 args；process() 里从 job["args"] 取用
  3. 在 mydemo.html 里改标题、说明和表单；导航栏里把自己那一行改成 /mydemo/
  4. 注册：demo.py 里 import 进来，并在 DEMOS 列表加一行 ("mydemo", "标题", mydemo)；
     其他页面（demos\\web\\*.html）的导航栏也加上 <a href="/mydemo/">标题</a>
  5. clean_cache.py 的 output_files() 里加上 outputs\\mydemo_demo，README 补一节用法
  6. 双击 clean_cache.bat 重启服务，打开 http://127.0.0.1:7860/mydemo/ 试一下

用到模型的写法可以参考：demos\\edit.py（照片 + 一句话）、demos\\fill.py（照片 + 画笔蒙版）、demos\\t2i.py（只有文字）。
更详细的说明（整体结构、每一步改什么、怎么调试、常见问题）见 docs\\new-demo.md。
"""
import io
import random
from pathlib import Path

from aiohttp import web
from PIL import Image

import clothes_swap as cs
from demos import common

NAME = "template"                        # TODO 改成你的名字
JOBS_DIR = common.OUTPUTS / f"{NAME}_demo"
# TODO 要用的模型：(加载节点, 参数名, 文件名, 缺了时给 fetch_model.py 的参数)。例如：
#   ("UNETLoader", "unet_name", "xxx.safetensors", "某仓库 split_files/diffusion_models/xxx.safetensors diffusion_models"),
REQUIRED = []

state = {"problem": None, "warm": False}  # 缺模型时的提示；是否已经跑过一次（第一次要加载模型，比较慢）


def prepare():
    """启动时调用一次：检查模型文件，缺了就记下提示（提交任务时显示），不影响其他 Demo。"""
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


def build_nodes(image, blur_radius):
    """API 格式的工作流。TODO 换成你的节点。

    cs.node(nodes, 编号, 节点类名, 标题, 输入=值, ...)：编号随便起，不重复就行；
    要接上一个节点的输出时写 [节点编号, 第几个输出]，比如 ["2", 0]。
    """
    nodes = {}
    cs.node(nodes, "1", "LoadImage", "输入照片", image=image)
    cs.node(nodes, "2", "ImageBlur", "模糊（示例节点）", image=["1", 0], blur_radius=blur_radius, sigma=blur_radius / 3)
    cs.node(nodes, "9", "SaveImage", "保存", images=["2", 0], filename_prefix=f"{NAME}_demo/result")
    return nodes


def process(job):
    """在显卡队列里处理一个任务。状态（排队、运行、完成、出错）和报错由 common.submit 负责；
    这里抛出 cs.SwapError 时，消息会原样显示在网页上。"""
    a = job["args"]
    job["stage"] = "处理中" if state["warm"] else "加载并处理"   # 网页上显示的进度文字
    common.ensure_server()                                       # ComfyUI 被关掉了就重新启动
    nodes = build_nodes(cs.upload_image(job["input"]), a["blur_radius"])
    outputs = cs.run(nodes, f"{NAME} {job['id']}")               # 提交工作流并等它跑完
    result = job["dir"] / "result.png"
    cs.fetch_output(outputs["9"]["images"][0], result)           # "9" 是 SaveImage 节点的编号
    state["warm"] = True
    # 结果和原图一样大时，网页可以拖动对比；如果你的工作流会改变尺寸，参考 edit.py 的 reference_view()
    job["files"]["result"] = result.name


async def create_job(request):
    """网页提交的表单：检查参数、保存照片、排进队列，返回任务 id。"""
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
    if len(prompt) > 2000:
        return common.bad("描述太长了，请控制在 2000 个字符以内")
    try:
        if prompt:
            common.check_photo_prompt(prompt)  # 改真人照片的 Demo 都要检查描述
        blur_radius = min(max(int(form.get("blur_radius") or 8), 1), 31)  # TODO 换成你的参数，记得限制范围
        seed = int(form["seed"]) if str(form.get("seed", "")).strip() else random.randrange(2**32)
    except cs.SwapError as e:
        return common.bad(str(e))
    except ValueError:
        return common.bad("数字格式不对")
    data = image.file.read()
    try:  # 先检查图片再建任务，坏文件不会在队列里留下一个永远不跑的任务
        with Image.open(io.BytesIO(data)) as im:
            im.verify()
    except Exception:
        return common.bad("这个文件不是能识别的图片")

    job = common.new_job(NAME, JOBS_DIR, {"prompt": prompt, "blur_radius": blur_radius}, seed)
    job["input"] = job["dir"] / f"input{suffix}"
    job["input"].write_bytes(data)
    job["files"]["input"] = job["input"].name   # files 里登记的文件，网页才能通过 files/<id>/<名字> 取到
    common.submit(job, process)
    return web.json_response({"id": job["id"]})


async def job_status(request):
    """网页每 1.5 秒查一次。common.status 已经带上状态、进度、排队、用时、种子和文件地址；
    想在页面上多显示什么，就作为关键字参数加在后面。"""
    job = common.own_job(request)
    return common.status(job, prompt=job["args"]["prompt"], blur_radius=job["args"]["blur_radius"],
                         warm=state["warm"])


def make_app():
    return common.make_app(NAME, f"{NAME}.html", [web.post("/api/jobs", create_job),
                                                   web.get("/api/jobs/{job_id}", job_status)])
