# 如何新建一个网页 Demo

网页 Demo（`run_demo.bat`，http://127.0.0.1:7860 ）里的每个标签页都是一个独立的小模块。新建一个 Demo，就是在 `demos/` 里加一个 Python 文件和一个页面，再在 `demo.py` 里登记一下。

最快的办法是从模板开始：`demos/template.py` 和 `demos/web/template.html`。模板本身就能跑：它只用了 ComfyUI 自带的“模糊”节点，不需要下载模型。复制改名以后先跑通，再把节点换成自己的模型。

## 先了解整体结构

```
浏览器 ──HTTP──▶ demo.py（127.0.0.1:7860）
                   ├─ /edit/  demos/edit.py    指令编辑
                   ├─ /fill/  demos/fill.py    局部重绘
                   ├─ /swap/  demos/swap.py    换装
                   ├─ /vswap/ demos/vswap.py   视频换装
                   ├─ /i2v/   demos/i2v.py     图生视频
                   ├─ /t2i/   demos/t2i.py     文生图
                   └─ /mydemo/ demos/mydemo.py 你新建的 Demo
                        └─ 共用 demos/common.py：显卡队列、任务、文件接口、内容检查
                                   │ 调用 clothes_swap.py 里和 ComfyUI 通信的函数
                                   ▼
                ComfyUI（127.0.0.1:8188，模型在 ComfyUI\models\）
```

我们的代码不 import ComfyUI，全部通过 HTTP 和它打交道：把 API 格式的工作流（一个“节点编号 → 节点”的字典）交给它执行，等它跑完，再把结果图取回来。

一次请求的完整流程：

1. 页面用 `POST api/jobs` 提交照片和参数。
2. `create_job()` 检查参数，把照片存进 `outputs\mydemo_demo\<任务 id>\`，排进显卡队列，返回任务 id。
3. 轮到它时，队列调用 `process(job)`：搭好工作流，上传照片给 ComfyUI，等它跑完，取回结果存进同一个目录。
4. 页面每 1.5 秒查一次 `api/jobs/<id>`，完成后用返回的文件地址显示结果。

所有 Demo 共用一个 ComfyUI 和一个只有一个线程的显卡队列，任务按提交顺序一个一个跑。

### 每个 Demo 模块的固定结构

| 函数 | 什么时候调用 | 做什么 |
|---|---|---|
| `prepare()` | `demo.py` 启动时 | 检查模型文件；缺了就记下提示，提交任务时显示给用户，不影响其他 Demo |
| `build_nodes(...)` | `process()` 里 | 拼出 API 格式的工作流 |
| `process(job)` | 显卡队列里 | 上传、执行、取回结果，必要时做后处理 |
| `create_job(request)` | 页面提交时 | 检查表单、保存上传的文件、建任务、排队 |
| `job_status(request)` | 页面轮询时 | 返回任务状态和要显示的信息 |
| `make_app()` | `demo.py` 启动时 | 返回这个 Demo 的子应用（页面 + 接口） |

### 可以直接用的工具函数

`demos/common.py`：

| 函数 | 作用 |
|---|---|
| `new_job(名字, 目录, args, seed, **其他字段)` | 建任务目录并登记，返回 `job` 字典 |
| `submit(job, process)` | 排进显卡队列；状态（排队、运行、完成、出错）和报错都由它处理 |
| `status(job, **其他字段)` | 状态接口的返回值，已经带上状态、进度、排队人数、用时、种子和文件地址 |
| `own_job(request)` | 取出网址里的任务，只认自己这个 Demo 的任务 |
| `bad(消息)` | 返回 400 和一条显示给用户的错误 |
| `make_app(名字, 页面文件, 路由)` | 生成子应用，页面和结果文件的路由都已经带上 |
| `ensure_server()` | ComfyUI 没在运行就启动它 |
| `check_photo_prompt(描述)` | 改真人照片用的描述检查（裸露、脱衣、透视、内衣、性暗示、未成年人），不通过时抛 `SwapError` |
| `OUTPUTS` | `outputs\` 目录 |

`clothes_swap.py`（下面写成 `cs`）：

| 函数 | 作用 |
|---|---|
| `cs.node(nodes, 编号, 节点类名, 标题, 输入=值, ...)` | 往工作流里加一个节点 |
| `cs.upload_image(路径)` | 把照片传给 ComfyUI，返回 `LoadImage` 用的文件名 |
| `cs.run(nodes, 标签)` | 提交工作流并等它跑完，返回各输出节点的结果 |
| `cs.fetch_output(图片信息, 保存路径)` | 把 ComfyUI 生成的图下载到本地 |
| `cs.api(路径)` | 直接调用 ComfyUI 的接口，比如 `/object_info/UNETLoader` |
| `cs.combo_options(info, 节点, 参数)` | 某个下拉参数的可选值，用来检查模型文件在不在 |
| `cs.SwapError` | 可以直接显示给用户的错误；在 `process()` 里抛出，消息会原样显示在网页上 |

## 第 1 步：准备模型，弄清楚工作流

1. **下载模型**：用 `fetch_model.py`，参数是仓库、仓库里的路径、`ComfyUI\models\` 下的目录：

   ```bat
   .venv\Scripts\python.exe fetch_model.py Comfy-Org/OneReward_repackaged split_files/diffusion_models/flux.1-fill-dev-OneReward-transformer_fp8.safetensors diffusion_models
   ```

   需要登录申请的仓库，先在 ModelScope 申请访问，再 `set MODELSCOPE_API_TOKEN=你的令牌`。

2. **找参考工作流**：最省事的是 ComfyUI 自带的官方模板，在 `.venv\Lib\site-packages\comfyui_workflow_templates_json\templates\`。模板里有要用的节点、参数和模型文件的下载地址。

3. **导出 API 格式**：双击 `run_comfyui.bat`，打开 http://127.0.0.1:8188 ，把模板跑通，再用菜单 Workflow → Export (API) 导出。导出的 JSON 就是代码里要写的东西：每个节点的 `class_type`（节点类名）和 `inputs`（输入名和值）。

4. **几个容易踩的坑**：
   - 模板里的子图（subgraph）：节点藏在 `definitions.subgraphs` 里，直接读模板 JSON 会漏掉；导出 API 格式时会自动展开。
   - 动态输入的名字带点号，比如 `ReferenceMultiLatent` 的 `resolution.megapixels`、`images.image0`。Python 里写成 `**{"resolution.megapixels": 1.0}`。
   - 网页界面里的参数是按顺序排的，API 里要用名字。拿不准时打开 http://127.0.0.1:8188/object_info/节点类名 查输入名、类型和取值范围。
   - 模型文件名要和 `ComfyUI\models\` 里的一模一样，否则 ComfyUI 会以“value not in list”拒绝整个工作流。

## 第 2 步：复制模板

下面用 `mydemo` 代表新 Demo 的名字，只用小写字母、数字和下划线：

```bat
copy demos\template.py demos\mydemo.py
copy demos\web\template.html demos\web\mydemo.html
```

## 第 3 步：改后端 `demos/mydemo.py`

模板里要改的地方都标了 `TODO`。

**名字和模型：**

```python
NAME = "mydemo"   # 决定网址 /mydemo/、结果目录 outputs\mydemo_demo\、页面 demos\web\mydemo.html
REQUIRED = [      # (加载节点, 参数名, 文件名, 缺了时给 fetch_model.py 的参数)
    ("UNETLoader", "unet_name", "xxx.safetensors", "某仓库 split_files/diffusion_models/xxx.safetensors diffusion_models"),
]
```

**工作流：**把导出的 JSON 一个节点一个节点地写成 `cs.node(...)`。导出的 JSON 里，一个节点长这样：

```json
"3": {"class_type": "KSampler", "inputs": {"model": ["31", 0], "seed": 42, "steps": 20, "cfg": 1, ...}}
```

写成：

```python
cs.node(nodes, "3", "KSampler", "采样", model=["31", 0], seed=seed, steps=steps, cfg=1.0, ...)
```

`["31", 0]` 的意思是“节点 31 的第 0 个输出”。编号随便起，不重复就行，沿用导出时的编号最方便对照。会变的值（照片、描述、种子、步数）做成 `build_nodes()` 的参数。

**`process(job)`**：模板里已经写好了“上传 → 执行 → 取回”。要改的通常只有两处：

- `build_nodes()` 的参数；
- `outputs["9"]` 里的 `"9"`，要改成你的 `SaveImage` 节点的编号。

结果需要后处理的话，也写在这里，比如贴回原图（参考 `fill.py`）或者对齐对比图（参考 `edit.py` 的 `reference_view()`）。

**`create_job(request)`**：表单里的每个新字段都要在这里读取并限制范围，再放进 `args`，`process()` 里从 `job["args"]` 取用：

```python
steps = min(max(int(form.get("steps") or 20), 4), 50)
```

改真人照片的 Demo，描述要先过 `common.check_photo_prompt(prompt)`（模板里已经写了）。

**`job_status(request)`**：想在页面上多显示什么，就加在 `common.status(job, ...)` 后面，页面里用 `s.字段名` 取。

## 第 4 步：改页面 `demos/web/mydemo.html`

页面里要改的地方也标了 `TODO`：

- 标题和说明。
- 导航栏：把最后一行改成 `<a href="/mydemo/" aria-current="page">标题</a>`。
- 表单字段：每个输入框的 `id` 就是提交时的字段名，要和 `create_job()` 里 `form.get("...")` 对上；提交时在 `for (const id of [...])` 里列出这些 id。
- 结果区：`show()` 里用 `s.files.result` 显示结果，用 `s.字段名` 显示 `job_status()` 返回的其他信息。

接口地址一律写相对路径（`api/jobs`，不是 `/api/jobs`），页面挂在哪个前缀下面都能用。

## 第 5 步：登记

1. `demo.py`：import 进来，在 `DEMOS` 列表里加一行，位置就是标签的顺序：

   ```python
   from demos import common, edit, fill, mydemo, swap, t2i
   DEMOS = [..., ("mydemo", "我的 Demo", mydemo)]
   ```

2. 其他页面（`demos\web\*.html`）的导航栏也加上 `<a href="/mydemo/">我的 Demo</a>`。
3. `clean_cache.py` 的 `output_files()` 里加上 `*(ROOT / "outputs" / "mydemo_demo").glob("*")`，清理时才会一起问要不要删。
4. README 补一节用法：要下载哪些模型、页面上怎么操作、结果在哪里。

## 第 6 步：运行和调试

- **让改动生效**：改了 Python 文件，双击 `clean_cache.bat` 重启服务；只改了页面，刷新浏览器就行。
- **打开**：http://127.0.0.1:7860/mydemo/
- **出错时看哪里**：
  - 参数不对、缺模型这类问题，页面上会直接显示提示。
  - ComfyUI 执行出错时，页面上会显示是哪个节点、什么原因。
  - 更详细的日志在 ComfyUI 的控制台窗口里，或者 `ComfyUI\user\` 下的 `.log` 文件。
  - ComfyUI 拒绝整个工作流（HTTP 400）时，基本都是输入名写错、少了必填输入，或者模型文件名不在可选列表里。用 `/object_info/节点类名` 对照着查。
- **不打断正在用的 Demo**：`demo.build_app()` 可以在另一个端口单独起一份完整服务来测：

  ```python
  import asyncio
  from aiohttp import web
  import demo

  async def main():
      runner = web.AppRunner(demo.build_app())
      await runner.setup()
      await web.TCPSite(runner, "127.0.0.1", 7871).start()
      await asyncio.Event().wait()   # 打开 http://127.0.0.1:7871/mydemo/ ，按 Ctrl+C 结束

  asyncio.run(main())
  ```

## 常见问题

- **一直显示“排队中”**：显卡队列是所有 Demo 共用的，前面有任务在跑。
- **第一次特别慢**：ComfyUI 要先把模型读进内存和显存。换到另一个 Demo 后的第一张图也会重新加载。可以参考模板里的 `state["warm"]`，在页面上提示用户。
- **结果和原图大小不一样，对比滑块对不齐**：很多模型会先把照片缩到约 100 万像素再生成。要么像 `fill.py` 那样把结果放大回原图尺寸，要么像 `edit.py` 的 `reference_view()` 那样把原图裁成和结果一样大。
- **显存不够、速度很慢**：优先用 fp8 或 int8 版本的模型；别和别的大模型同时跑；后台的 Blender、游戏这类程序会占内存和显存。
- **页面打不开（404）**：检查 `demo.py` 里有没有登记，名字和 `NAME` 是否一致，改完是否重启过服务。
