# 如何给 app 加新模型

`app\` 是可以换模型的换装程序（说明见 [`app/README.md`](../app/README.md)）。这篇讲以后有了新模型，怎么把它加进去。

分三种情况，改的地方一种比一种多：

| 情况 | 要改什么 | 例子 |
|---|---|---|
| 一、同类模型 | 只在 `app\models.json` 里加一项 | FLUX.1 Fill dev 的其他精度或微调版；FLUX 3 Image Klein 的未蒸馏版 |
| 二、做法一样，细节不同 | `app\pipeline.py` 里的一个函数 | 加载方式不一样；要用负面提示词 |
| 三、新的架构 | 在 `app\pipeline.py` 里加一种 `kind` | Stable Diffusion 1.5、Mage-Flow-Edit、Qwen-Image、FLUX.2 klein |

文中标了“实测”的，是 2026-12-13 在这台机器上跑通过的；标了“没有实测”的，只核对过节点和接线，没有下载模型跑。

## 先了解结构

```
swap.py（命令行）        server.py（网页，127.0.0.1:7861）
       └───────────┬───────────┘
              pipeline.py    读 models.json → 检查描述 → 搭工作流 → swap_one() 处理一张图
                   │
              client.py      通过 HTTP 把工作流交给 ComfyUI，传照片、取结果
                   ▼
         ComfyUI（127.0.0.1:8188，模型在 ComfyUI\models\）
```

`models.json` 里每个模型有一个 `kind`，它决定用 `pipeline.py` 里的哪个函数搭工作流：

| kind | 函数 | 做法 |
|---|---|---|
| `fill` | `fill_nodes()` | SAM3 找到衣物 → 蒙版外扩、羽化 → 在蒙版里重画 → 低强度再画一遍 → 按蒙版贴回原图 |
| `edit` | `edit_nodes()` | 把“把 X 换成 Y”写成指令，整张图重新生成 → 在结果图上再找一次衣物 → 按新旧蒙版的并集贴回原图 |

处理一张图（`swap_one()`）分两段：

1. 第一段只跑识别：`input_nodes()` + `mask_nodes()`。没找到衣物就到此为止，不会白跑一遍重画。
2. 第二段跑完整的工作流：`build_nodes()` 按 `kind` 调对应的函数。第一段算过的节点 ComfyUI 有缓存，不会重算。

### 节点编号

工作流是一个“编号 → 节点”的字典。几个搭工作流的函数靠固定的编号互相引用，写新函数时沿用它们：

| 编号 | 节点 | 谁加的 | 用法 |
|---|---|---|---|
| 1 | `LoadImage` | `input_nodes()` | 原图，原分辨率 |
| 2 | `ImageScaleToTotalPixels` | `input_nodes()` | 工作图：约 1 百万像素，边长是 16 的倍数。模型看到的是它 |
| 3 | `CheckpointLoaderSimple` | `input_nodes()` | SAM3。它的文本编码器是 `["3", 1]` |
| 4、5 | `CLIPTextEncode`、`SAM3_Detect` | `input_nodes()` | 在工作图上找要换的衣物，蒙版是 `["5", 0]`（函数的第二个返回值） |
| 6、7 | `GrowMask`、`ImageBlur` | `mask_nodes()` | 外扩、羽化后的蒙版是 `["7", 0]` |
| 25、29、30、31 | `MaskToImage`、`PreviewImage`、`ImageScale`、`PreviewImage` | `mask_nodes()` | 蒙版存成图（29），再缩成小图算覆盖率（31） |
| 8、9、10 | `UNETLoader`、`CLIPLoader` 或 `DualCLIPLoader`、`VAELoader` | `model_nodes()` | 模型 `["8", 0]`、文本编码器 `["9", 0]`、VAE `["10", 0]` |
| 12、13、14 | `CLIPTextEncode`、`FluxGuidance`（引导强度不是 0 时才有）、`ConditioningZeroOut` | `model_nodes()` | 正面条件是函数的返回值，空的负面条件是 `["14", 0]` |
| 15、16、21 | 条件节点、`KSampler` | 每种 kind 自己 | 模型怎么拿到照片和文字、怎么采样 |
| 22 | `VAEDecode` 或 `VAEDecodeTiled` | 每种 kind 自己 | 模型生成的图，要和节点 2 一样大 |
| 23 | `ImageCompositeMasked` | `fill_nodes()`、`paste_nodes()` | 按蒙版把节点 22 贴回节点 1 |
| 24、26、27、28 | `PreviewImage`、`ImageStitch` | `output_nodes()` | 结果（24）和“原图 \| 蒙版 \| 结果”对比图（28） |
| 50、51、52 | `CLIPTextEncode`、`SAM3_Detect`、`MaskComposite` | `paste_nodes()` | 在结果图上再找一次衣物，和旧蒙版合并 |

`swap_one()` 只从 24、28 取结果，用到蒙版时再从 29、31 取。新函数只要最后调用 `output_nodes()`（要蒙版的话先调 `mask_nodes()`），这几个节点就都有了。

### 可以直接用的函数

都在 `app\pipeline.py` 里：

| 函数 | 作用 |
|---|---|
| `node(n, 编号, 节点类名, 标题, 输入=值, ...)` | 往工作流里加一个节点 |
| `input_nodes(image, model, o)` | 节点 1–5：读照片、缩成工作图、SAM3 找衣物。返回 `(工作流, 蒙版的引用)` |
| `mask_nodes(n, 蒙版, o)` | 节点 6、7、25、29、30、31：外扩、羽化、存蒙版 |
| `model_nodes(n, model, 文字, guidance, 标题)` | 节点 8–14：加载模型、把文字编码成条件。返回正面条件的引用 |
| `paste_nodes(n, 旧蒙版, o)` | 整图重新生成的模型共用的收尾：贴回原图（或者原样输出），连同 `output_nodes()` |
| `output_nodes(n, 结果, with_mask)` | 节点 24–28：存结果和对比图 |
| `instruction(o)` | 把“要换的衣物 + 新衣服的描述”写成一句英文指令 |
| `detect(n, 编号, 图, 文字, 阈值, 标题)` | 在任意一张图上用 SAM3 按文字找东西，返回蒙版的引用 |

## 第 0 步：先看官方怎么用这个模型

属于哪种情况，看它在 ComfyUI 里的官方用法用了哪些节点。

1. **找模板。** ComfyUI 自带官方模板，文件在 `.venv\Lib\site-packages\comfyui_workflow_templates_json\templates\`，文件名里带模型的名字，比如 `image_mage_flow_edit_turbo_int8.json`。模板里有节点、参数和模型文件的下载地址。
2. **导出 API 格式。** 打开 ComfyUI 的网页（http://127.0.0.1:8188 ），在模板里找到它，跑通，再用工作流菜单里的“导出（API）”存成 JSON。里面就是每个节点的 `class_type`（节点类名）和 `inputs`（输入名和值），和我们代码里写的是同一种东西。
3. **和现有的对照。** 导出一份现有的工作流放在旁边比：

   ```bat
   python swap.py examples\woman.jpg --target skirt --prompt "a red skirt" --export-workflow x
   ```

   会得到 `x_onereward.json`（导出之后它还会照常把这张图换完）。加 `--model klein` 导出的就是指令编辑那一种。

对照下面这张表判断：

| 官方用法里的节点 | 属于 |
|---|---|
| `UNETLoader` + `DualCLIPLoader` + `InpaintModelConditioning` + `KSampler` | `fill`，情况一 |
| `UNETLoader` + `CLIPLoader` + `ReferenceMultiLatent` + `KSampler` | `edit`，情况一 |
| 和上面一样，只是多了或换了加载节点、cfg 不是 1 | 情况二 |
| 出现了别的条件节点或采样节点，比如 `TextEncodeQwenImage21`、`TextEncodeMageFlowEdit`、`SamplerCustomAdvanced` | 情况三 |

拿不准某个节点有哪些输入时，打开 http://127.0.0.1:8188/object_info/节点类名 查。

## 情况一：同类模型，只改 models.json

1. 把模型文件放进 ComfyUI 的 `models` 下对应的目录：扩散模型在 `diffusion_models`，文本编码器在 `text_encoders`，VAE 在 `vae`。
2. 在 `app\models.json` 的 `models` 里加一项，`id` 不要和已有的重复。每个字段的含义见 [`app/README.md`](../app/README.md) 的“模型清单”一节。
3. 想让 `download.py` 能下载它，再在 `files` 里登记每个文件的仓库和路径（见下面的例子）。
4. 运行 `python swap.py --list`，看它是不是“可用”。网页不用重启，刷新一下就能选。

**例子（实测）：把 FLUX.1 Fill dev 按 fp8 加载，登记成另一个模型。** 文件是现成的，只加这一项、不改代码，换装那一步用了 78 秒。

```json
{
  "id": "fill-dev-fp8",
  "name": "FLUX.1 Fill dev（fp8 加载）",
  "kind": "fill",
  "about": "和 FLUX.1 Fill dev 是同一个文件，加载时转成 fp8。",
  "unet": "flux1-fill-dev.safetensors",
  "weight_dtype": "fp8_e4m3fn",
  "text_encoders": ["clip_l.safetensors", "t5xxl_fp16.safetensors"],
  "clip_type": "flux",
  "vae": "ae.safetensors",
  "sampler": "euler",
  "scheduler": "normal",
  "steps": 20,
  "guidance": 30,
  "refine": 0.35
}
```

**例子（没有实测）：FLUX 3 Image Klein 的未蒸馏版。** 它的官方模板 `image_flux3_klein_image_edit` 和蒸馏版用的节点一样，只是模型文件不同、步数是 50。把 `klein` 那一项复制一份，改这三个字段：

```json
"id": "klein-base",
"unet": "flux3-image-klein-base-int8-convrot.safetensors",
"steps": 50,
```

`files` 里登记下载地址的写法（`path` 是文件在仓库里的路径；要登录申请的仓库加 `"gated": true`）：

```json
"flux3-image-klein-base-int8-convrot.safetensors": {
  "repo": "black-forest-labs/flux-3-image-klein-comfy",
  "path": "diffusion_models/flux3-image-klein-base-int8-convrot.safetensors",
  "size": "大小写在这里，只用来显示",
  "gated": true
}
```

## 情况二：做法一样，细节不同

改 `app\pipeline.py` 里对应的那个函数：

| 不一样的地方 | 改哪里 |
|---|---|
| 采样器、调度器、步数、引导强度、细节修复强度 | 不用改代码，都是 `models.json` 里的字段 |
| 加载方式：三个文本编码器、要挂 LoRA、模型后面要接 `ModelSampling…` 之类的节点 | `model_nodes()`。加载节点都在这个函数里，别的函数只引用 `["8", 0]`、`["9", 0]`、`["10", 0]` |
| 要用真正的负面提示词、cfg 大于 1 | `fill_nodes()` / `edit_nodes()` 里写死的 `cfg=1.0`，以及 `model_nodes()` 里当负面条件用的 `ConditioningZeroOut`（节点 14） |
| 模型文件不在 `diffusion_models`、`text_encoders`、`vae` 这三个目录里 | `needed_files()`。检查缺不缺文件、`download.py` 往哪里放，都靠它 |
| 生成的图要求边长是 32 的倍数之类 | `input_nodes()` 里 `ImageScaleToTotalPixels` 的 `resolution_steps` |

改动只对某一个模型生效的话，在 `models.json` 里给它加一个自己的字段，再在函数里读。`load_models()` 会把 `models.json` 里的字段原样带进 `model` 这个字典，所以新字段不用另外登记，`model.get("字段名")` 直接能读到。

比如给某个模型开负面提示词，写法大致是这样（示意，没有实测）：

```python
# model_nodes() 里，原来是：
node(n, "14", "ConditioningZeroOut", "空负面条件（cfg=1 用不到）", conditioning=["12", 0])
# 改成：这个模型在 models.json 里写了 "negative" 就用它
if model.get("negative"):
    node(n, "14", "CLIPTextEncode", "不想要的内容", clip=["9", 0], text=model["negative"])
else:
    node(n, "14", "ConditioningZeroOut", "空负面条件（cfg=1 用不到）", conditioning=["12", 0])
```

光这样还不够：cfg 是 1 的时候负面提示词不起作用，所以 `fill_nodes()` / `edit_nodes()` 里的 `cfg=1.0` 也要改成 `cfg=model.get("cfg", 1.0)`，再在 `models.json` 里给这个模型写上 `"cfg"`。

## 情况三：新的架构，加一种 kind

要改的地方一共六处。先列清单，后面用一个实测过的例子走一遍。

1. `pipeline.py`：新写一个搭工作流的函数。
2. `pipeline.py` 的 `build_nodes()`：让新的 kind 走新函数。
3. `pipeline.py` 的 `load_models()`：允许的 kind 和必填的字段都写在里面。
4. `pipeline.py` 的 `needed_files()` 和 `check_model()`：它要哪些文件、哪些节点。`check_model()` 里写上节点名，ComfyUI 版本太旧时会直接提示。
5. 按 kind 做判断的三处：`pipeline.py` 的 `check_request()`、`swap_one()`，`server.py` 的 `process()`。
6. 显示的名字：`swap.py` 的 `KIND_NAMES`，`web\index.html` 开头的 `KIND` 和 `NOTE`。

### 例子（实测）：Stable Diffusion 1.5

用它当例子是因为模型文件仓库里现成就有（`checkpoints\v1-5-pruned-emaonly-fp16.safetensors`），不用下载就能跟着做一遍。它和现有两种都不一样：扩散模型、文本编码器、VAE 打包在一个 checkpoint 里，要用真正的负面提示词，cfg 是 7。

下面的改动加上之后，识别 2 秒、换装 18 秒，结果是这样（原图 | 蒙版 | 结果，照片是 FLUX 生成的虚构人物）：

![SD1.5 把黑色短裙换成格纹百褶裙](images/add-model-sd15.jpg)

**`models.json` 加一项。** 新的 kind 叫 `sd`，文件用 `checkpoint` 字段，cfg 写在 `cfg` 字段里：

```json
{
  "id": "sd15",
  "name": "Stable Diffusion 1.5",
  "kind": "sd",
  "about": "老一代的小模型，2GB，速度快，画质比不上 FLUX。",
  "checkpoint": "v1-5-pruned-emaonly-fp16.safetensors",
  "sampler": "dpmpp_2m",
  "scheduler": "karras",
  "steps": 25,
  "cfg": 7
}
```

**第 1 处：新写 `sd_nodes()`。** 前两行和最后两行是现成的积木，中间是从官方用法照搬的：

```python
def sd_nodes(image, model, o, seed, steps):
    """Stable Diffusion 1.5 的局部重绘：一体化的 checkpoint，有真正的负面提示词，cfg 大于 1。"""
    n, mask = input_nodes(image, model, o)
    mask_nodes(n, mask, o)
    node(n, "8", "CheckpointLoaderSimple", f"加载 {model['name']}", ckpt_name=model["checkpoint"])
    node(n, "12", "CLIPTextEncode", "新衣服的描述", clip=["8", 1], text=o.prompt)
    node(n, "14", "CLIPTextEncode", "不想要的内容", clip=["8", 1], text="blurry, deformed, low quality")
    node(n, "15", "VAEEncode", "照片编码成 latent", pixels=["2", 0], vae=["8", 2])
    node(n, "17", "SetLatentNoiseMask", "只重画蒙版里面", samples=["15", 0], mask=["7", 0])
    node(n, "16", "KSampler", "重绘采样", model=["8", 0], seed=seed, steps=steps, cfg=model.get("cfg", 7.0),
         sampler_name=model["sampler"], scheduler=model["scheduler"], positive=["12", 0], negative=["14", 0],
         latent_image=["17", 0], denoise=1.0)
    node(n, "22", "VAEDecode", "解码", samples=["16", 0], vae=["8", 2])
    node(n, "23", "ImageCompositeMasked", "按蒙版贴回原图（原分辨率）", destination=["1", 0], source=["22", 0], x=0, y=0,
         resize_source=True, mask=["7", 0])
    output_nodes(n, ["23", 0], with_mask=True)
    return n
```

**第 2 处：`build_nodes()`。** 在 `steps = …` 那一行后面加两行：

```python
    steps = o.steps or model["steps"]
    if model["kind"] == "sd":                           # 加这两行
        return sd_nodes(image, model, o, seed, steps)
```

**第 3 处：`load_models()`。** 这种模型没有 `unet`、`text_encoders` 这些字段，必填项要按 kind 分开，kind 的白名单也加上它：

```python
        # sd 类是一体化的 checkpoint：扩散模型、文本编码器和 VAE 都在一个文件里
        parts = ("checkpoint",) if m.get("kind") == "sd" else ("unet", "text_encoders", "clip_type", "vae")
        absent = [k for k in ("id", "name", "kind", "steps", *parts) if not m.get(k)]
        if absent:
            raise SwapError(f"models.json 里的模型 {m.get('id', '?')} 缺少字段：{', '.join(absent)}")
        if m["kind"] not in ("fill", "edit", "sd"):
            raise SwapError(f"models.json 里模型 {m['id']} 的 kind 只能是 fill、edit 或 sd")
        if m["kind"] != "sd" and len(m["text_encoders"]) not in (1, 2):
            raise SwapError(f"models.json 里模型 {m['id']} 的 text_encoders 要写 1 个或 2 个文件")
```

**第 4 处：`needed_files()`。** 它的文件在 `checkpoints` 目录里。这个例子没用新节点，`check_model()` 不用动：

```python
    if model["kind"] == "sd":
        return [("checkpoints", model["detector"]), ("checkpoints", model["checkpoint"])]
```

**第 5 处：按 kind 做的判断。** 它和 `fill` 一样必须先有蒙版，所以 `swap_one()` 和 `server.py` 的 `process()` 里各改一个词：

```python
    if model["kind"] in ("fill", "sd") or o.paste_back or o.mask_only:           # pipeline.py 的 swap_one()
    uses_mask = model["kind"] in ("fill", "sd") or o.paste_back or o.mask_only   # server.py 的 process()
```

**第 6 处：显示的名字。**

```python
KIND_NAMES = {"fill": "局部重绘", "edit": "指令编辑", "sd": "局部重绘（SD）"}   # swap.py
```

```js
const KIND = { fill: '局部重绘', edit: '指令编辑', sd: '局部重绘（SD）' };       // web\index.html
const NOTE = {
  ...
  sd: '也可以直接填英文，多个用逗号分隔，一次换几件。新衣服只能画在识别出的衣服范围里。',
};
```

网页上只给某一类模型看的选项，是带 `data-kind` 属性的那几个元素（引导强度、细节修复强度是 `data-kind="fill"`，“只改衣服区域”和长袖、长裙的示例是 `data-kind="edit"`）。`sd` 用不到它们，所以不用改；新的 kind 需要其中某个选项时，给那个元素换一种标记方式，或者再加一份。

改完跑一遍：

```bat
python swap.py examples\woman.jpg --model sd15 --seed 1 --target skirt --prompt "a knee-length red and green tartan pleated skirt"
```

### 例子（没有实测）：指令编辑类的模型，以 Mage-Flow-Edit 为例

以后要加的新模型多半是这一类：一句指令改整张图。它们的区别主要在“模型怎么拿到照片和指令”这一个节点上，前面的识别和后面的贴回原图都可以用现成的函数。

Mage-Flow-Edit 的官方模板（`image_mage_flow_edit_turbo_int8`）用的是它专用的 `TextEncodeMageFlowEdit`：照片和指令一起交给这个节点，它一次给出正面条件、负面条件和空 latent。照着 `edit_nodes()` 写出来是这样：

```python
def mage_nodes(image, model, o, seed, steps):
    """Mage-Flow-Edit：照片和指令一起交给它专用的编码节点。照官方模板 image_mage_flow_edit_turbo_int8 写的。"""
    n, old_mask = input_nodes(image, model, o)
    node(n, "8", "UNETLoader", f"加载 {model['name']}", unet_name=model["unet"], weight_dtype=model["weight_dtype"])
    node(n, "9", "CLIPLoader", "加载文本编码器", clip_name=model["text_encoders"][0], type=model["clip_type"],
         device="default")
    node(n, "10", "VAELoader", "加载 VAE", vae_name=model["vae"])
    # 这个节点一次给出正面条件、负面条件和空 latent；宽高写 0 表示和参考图一样大
    node(n, "15", "TextEncodeMageFlowEdit", "指令 + 参考图", clip=["9", 0], vae=["10", 0], prompt=instruction(o),
         negative_prompt="", width=0, height=0, batch_size=1, **{"images.image_1": ["2", 0]})
    node(n, "16", "KSampler", "采样", model=["8", 0], seed=seed, steps=steps, cfg=1.0, sampler_name=model["sampler"],
         scheduler=model["scheduler"], positive=["15", 0], negative=["15", 1], latent_image=["15", 2], denoise=1.0)
    node(n, "22", "VAEDecode", "解码", samples=["16", 0], vae=["10", 0])
    paste_nodes(n, old_mask, o)
    return n
```

这段代码交给 ComfyUI v0.48.0 校验过：它只报了三个模型文件不在列表里，节点名、输入名和接线都没有问题。模型没有下载，所以没有实跑，效果和速度都不知道。

`models.json` 里的一项（文件名和参数取自模板：4 步、cfg 1、euler / simple）：

```json
{
  "id": "mage-turbo",
  "name": "Mage-Flow-Edit Turbo",
  "kind": "mage",
  "about": "指令编辑模型，蒸馏版，4 步。",
  "unet": "mage_flow_edit_turbo_int8_convrot.safetensors",
  "text_encoders": ["qwen3vl_4b_bf16.safetensors"],
  "clip_type": "mage",
  "vae": "mage_flow_vae_bf16.safetensors",
  "sampler": "euler",
  "scheduler": "simple",
  "steps": 4
}
```

三个文件都在 `Comfy-Org/Mage-Flow` 这个仓库里，路径分别是 `diffusion_models/…`、`text_encoders/…`、`vae/…`，照情况一的写法登记进 `files` 就能用 `download.py` 下载。

其余五处：

- **第 2、6 处**和 SD1.5 的例子一样：`build_nodes()` 里让 `mage` 走 `mage_nodes()`，再补上显示的名字。
- **第 3 处**：它的字段和现有的模型一样，只要把 `mage` 加进 kind 的白名单。
- **第 4 处**：文件还是那三个目录，`needed_files()` 不用改；`check_model()` 里把 `TextEncodeMageFlowEdit` 加进要检查的节点。
- **第 5 处**：它和 `edit` 是一类，凡是写着 `kind == "edit"` 的地方都要把它算进去，改成 `kind in ("edit", "mage")`：
  - `check_request()`：描述会被写成一句指令，检查描述时要连这句指令一起查。
  - `swap_one()` 末尾：贴回原图用的是“旧衣服 + 新衣服”合并后的蒙版，要从第二段的结果里再取一次。
  - `swap_one()` 开头和 `server.py` 的 `process()` 里那个 `kind == "fill"` 的判断不用动：不贴回原图时它不需要蒙版，和 `edit` 一样。

写这一类函数要注意一件事：节点 22 生成的图必须和节点 2 一样大，贴回原图时才对得上。节点 2 的边长是 16 的倍数；模型要求别的倍数时（比如 Qwen-Image-2.1 的 `TextEncodeQwenImage21` 会把参考图取成 32 的倍数），把 `input_nodes()` 里的 `resolution_steps` 改成它要的数。

### 核对过模板的其他模型

按 ComfyUI v0.48.0 自带的模板，这几个模型也都属于情况三。它们都没有下载过，表里只是模板里和现有做法不同的节点：

| 模型 | 模板 | 不同的节点 |
|---|---|---|
| Qwen-Image-2.1 | `image_qwen_image_2_1_turbo_image_edit` | `TextEncodeQwenImage21`（照片直接交给它）、`QwenImage21Cache`、`ManualSigmas`、`CFGGuider`、`SamplerCustomAdvanced` |
| Qwen-Image-Edit 2511 | `image_qwen_image_edit_2511_int8` | `TextEncodeQwenImageEditPlus`、`ModelSamplingAuraFlow`、`CFGNorm`，`KSampler` 的 cfg 是 3 |
| FLUX.2 klein 4B | `image_flux2_klein_image_edit_4b_distilled` | `ReferenceLatent`、`Flux2Scheduler`、`CFGGuider`、`SamplerCustomAdvanced` |

## 改完怎么验证

1. `python swap.py --list`：新模型出现了，状态是“可用”。写着“缺 N 个文件”就是文件名或目录不对。
2. `python swap.py examples\woman.jpg --model 新的id --target skirt --mask-only`：识别这一段和模型无关，几秒钟，先确认整条链路通。
3. `python swap.py examples\woman.jpg --model 新的id --seed 1 --target skirt --prompt "a knee-length red tartan pleated skirt"`：真跑一张，看 `outputs\cli\` 里的 `*_compare.png`。
4. 想看 ComfyUI 实际收到了什么，加 `--export-workflow x`，把导出的 JSON 拖进 ComfyUI 的网页。
5. 和别的模型比：`--model all --seed 1`，同一张图、同一个种子每个模型各跑一遍。
6. 网页：只改了 `models.json` 刷新浏览器就行；改了 `.py` 要双击 `clean_cache.bat` 重启。

命令行每次运行都重新读代码，所以调试时先用命令行。

## 常见问题

- **“models.json 里的模型 … 缺少字段”**：必填的字段没写全。必填项在 `load_models()` 里。
- **“模型“…”缺少文件”**：文件名和 ComfyUI 的 `models` 目录里的不完全一样，或者放错了目录。文件是在 ComfyUI 开着的时候放进去的也没关系，每次检查都会重新问它。
- **“ComfyUI 拒绝了这个工作流”，后面跟着一段 JSON**：工作流没通过 ComfyUI 的检查，一个节点都没跑。看 JSON 里 `node_errors` 下每个节点的 `type`：
  - `value_not_in_list`：模型文件名不在可选列表里，或者下拉参数的值写错了。
  - `required_input_missing`：少写了一个必填的输入。
  - `return_type_mismatch`：连线的类型不对，多半是输出序号写错了，比如把 `["8", 1]` 写成了 `["8", 0]`。
  - `missing_node_type`：这个版本的 ComfyUI 没有这个节点。
- **“ComfyUI 执行出错（…，节点 …）”**：工作流通过了检查，跑到那个节点时出的错。文本编码器或 `clip_type` 和模型不配套时，一般在采样节点上报错。
- **贴回原图后新衣服错位**：模型生成的图（节点 22）和工作图（节点 2）不一样大。见上面关于 `resolution_steps` 的说明。
- **网页上没有新模型，或者行为还是旧的**：刷新浏览器；改了 `.py` 的话双击 `clean_cache.bat`。
- **换到新模型后的第一张特别慢**：ComfyUI 要先把它读进内存和显存，之后就快了。

## 别忘了

- 这里改的是真人照片。描述检查（`check_request()`）对所有 kind 都生效；新的 kind 如果把描述写成指令，要像上面第 5 处那样把这句指令也交给它查。
- 加了新模型以后，在 `app\README.md` 的“能选的模型”表里补一行：大小、耗时、许可。
