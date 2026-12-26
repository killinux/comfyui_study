"""网页 Demo 合集：指令编辑、局部重绘、换装、视频换装、图生视频（两页）、文生图七个页面在同一个地址，用页面顶部的标签切换。

在 E:\\code\\othercode\\comfyui_study 下运行（或者双击 run_demo.bat）：
    .venv\\Scripts\\python.exe demo.py
浏览器会自动打开 http://127.0.0.1:7860 。加 --no-browser 则不自动打开浏览器。

ComfyUI 没开的话会在后台自动启动，关掉本程序时一起关闭；先开了 run_comfyui.bat 的话就直接用它，关掉本程序时它不受影响。
所有 Demo 共用一个 ComfyUI 和一个显卡队列：任务按提交顺序一个一个跑，换到另一个 Demo 后的第一张图要重新加载模型。
某个 Demo 缺模型时其他 Demo 照常能用，缺的那个在提交时提示怎么下载。

代码在 demos/ 里：common.py 是共用部分，edit.py / fill.py / swap.py / vswap.py / i2v.py / ltx.py / t2i.py 各是一个 Demo，页面在 demos/web/。
"""
import sys
import threading
import webbrowser

from aiohttp import web

import clothes_swap as cs
from demos import common, edit, fill, i2v, ltx, swap, t2i, vswap

HOST, PORT = "127.0.0.1", 7860
DEMOS = [("edit", "指令编辑（FLUX 3 Image Klein）", edit),   # 第一个是首页
         ("fill", "局部重绘（OneReward）", fill),
         ("swap", "换装（FLUX.1 Fill）", swap),
         ("vswap", "视频换装（Wan2.1 VACE）", vswap),
         ("i2v", "图生视频（Wan2.2 / MiniMax H3）", i2v),
         ("ltx", "图生视频（LTX-2.5）", ltx),
         ("t2i", "文生图（FLUX.1）", t2i)]


def redirect(location):
    async def handler(request):
        raise web.HTTPFound(location)
    return handler


def build_app():
    """检查各 Demo 的模型并组装应用（ComfyUI 要已经在运行）。缺模型的 Demo 照样挂上，提交时提示怎么下载。"""
    app = web.Application(client_max_size=30 * 1024 * 1024)  # 上传的照片最大 30MB
    app.router.add_get("/", redirect(f"/{DEMOS[0][0]}/"))
    for path, title, module in DEMOS:
        problem = module.prepare()
        print(f"{title}：{'就绪' if not problem else problem}", flush=True)
        app.router.add_get(f"/{path}", redirect(f"/{path}/"))
        app.add_subapp(f"/{path}", module.make_app())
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
