"""网页 Demo 合集：指令编辑、局部重绘、换装、视频换装、图生视频、文生图都在同一个地址，用页面顶部的标签切换。

在 E:\\code\\othercode\\comfyui_study 下运行（或者双击 run_demo.bat）：
    .venv\\Scripts\\python.exe demo.py
浏览器会自动打开 http://127.0.0.1:7860 。加 --no-browser 则不自动打开浏览器。

ComfyUI 没开的话会在后台自动启动，关掉本程序时一起关闭；先开了 run_comfyui.bat 的话就直接用它，关掉本程序时它不受影响。
所有 Demo 共用一个 ComfyUI 和一个显卡队列：任务按提交顺序一个一个跑，换到另一个 Demo 后的第一张图要重新加载模型。
某个 Demo 缺模型时其他 Demo 照常能用，缺的那个在提交时提示怎么下载。

有哪些标签页、什么顺序，看下面的 DEMOS。代码在 demos/ 里：common.py 是共用部分，其他每个 py 文件是一个 Demo，
页面是 demos/web/ 里同名的 html。
"""
import importlib
import sys
import threading
import webbrowser

from aiohttp import web

import clothes_swap as cs
from demos import common

HOST, PORT = "127.0.0.1", 7860

# 顶部的标签页，从左到右，第一个是首页。每行是 (名字, 标签上的字)，名字既是网址，也是 demos/ 里 py 文件的名字。
# 不想要哪一页，注释掉那一行就行：网址、所有页面顶部的标签、启动时的模型检查会一起去掉。
DEMOS = [
    ("edit", "指令编辑 · FLUX 3 Klein"),
    ("fill", "局部重绘 · OneReward"),
    ("swap", "换装 · FLUX.1 Fill"),
    ("vswap", "视频换装 · Wan VACE"),
    ("video", "图生视频 · 官方模型"),    # 里面有哪些模型，看 demos/video.py 的第二部分
    ("i2v", "图生视频 · Wan2.2"),        # 旧的图生视频页，模型写在根目录的 i2v.py 里
    ("t2i", "文生图 · FLUX.1"),
]


def redirect(location):
    async def handler(request):
        raise web.HTTPFound(location)
    return handler


def build_app():
    """检查各 Demo 的模型并组装应用（ComfyUI 要已经在运行）。缺模型的 Demo 照样挂上，提交时提示怎么下载。"""
    app = web.Application(client_max_size=30 * 1024 * 1024)  # 上传的照片最大 30MB
    app.router.add_get("/", redirect(f"/{DEMOS[0][0]}/"))
    common.TABS[:] = DEMOS   # 各页面顶部的标签按它生成
    for name, label in DEMOS:
        module = importlib.import_module(f"demos.{name}")
        problem = module.prepare()
        print(f"{label}：{'就绪' if not problem else problem}", flush=True)
        app.router.add_get(f"/{name}", redirect(f"/{name}/"))
        app.add_subapp(f"/{name}", module.make_app())
    return app


def main():
    sys.stdout.reconfigure(errors="replace")
    try:
        common.ensure_server()
    except cs.SwapError as e:
        sys.exit(str(e))

    app = build_app()
    url = f"http://{HOST}:{PORT}"

    async def announce(_app):
        print(f"Demo 已启动：{url}（按 Ctrl+C 或关掉窗口退出）", flush=True)
        if "--no-browser" not in sys.argv:
            threading.Timer(1.0, webbrowser.open, [url]).start()

    app.on_startup.append(announce)
    try:
        web.run_app(app, host=HOST, port=PORT, print=None)
    finally:
        common.worker.shutdown(wait=False, cancel_futures=True)
        if common.comfy["proc"]:
            cs.stop_server(common.comfy["proc"])


if __name__ == "__main__":
    main()
