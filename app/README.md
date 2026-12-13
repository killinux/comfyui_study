# app：可以换模型的换装

上传一张人物照片，选要换的衣物，写一句新衣服的描述，自动换装。**重画用哪个模型可以随时换**：模型登记在 `models.json` 里，网页上点一下、命令行加 `--model` 就切换。

![同一张照片、同一个种子，三个模型各换一遍](examples/models_compare.jpg)

上图是同一张照片、同一个随机种子、同一句描述（`an ankle-length flowing black pleated maxi skirt`，及踝的黑色百褶长裙）在三个模型上的结果：两个局部重绘模型只能在原来短裙的范围里画，指令编辑模型把裙子改长了。照片里是 FLUX 生成的虚构人物，命令是：

```bat
python swap.py examples\woman.jpg --model all --seed 505 --target skirt --prompt "an ankle-length flowing black pleated maxi skirt"
```

这个目录是完整的：代码、页面、模型清单、下载脚本和一张示例照片都在这里，只用 Python 标准库（3.9 以上，不用装任何包），不引用目录外的任何代码。运行时它通过 HTTP 接口调用一个 ComfyUI，连哪个、去哪里启动都写在 `config.json` 里。

## 能选的模型

| id | 模型 | 类型 | 大小 | 每张耗时 | 特点 |
|---|---|---|---|---|---|
| `onereward`（默认） | OneReward | 局部重绘 | 11.9GB | 约 80 秒 | 字节跳动在 FLUX.1 Fill dev 上用人类偏好微调的版本。CC BY-NC 4.0，只能非商用 |
| `fill-dev` | FLUX.1 Fill dev | 局部重绘 | 23.8GB | 约 100–110 秒 | 官方的局部重绘模型。放不进 16GB 显存，是三个里最慢的 |
| `klein` | FLUX 3 Image Klein | 指令编辑 | 5.8GB | 约 30–40 秒 | 不受原衣服轮廓限制，能把短袖改成长袖、短裙改成长裙；速度最快 |

耗时是 2026-12-13 在 RTX 4090 Laptop（16GB）+ 64GB 内存上实测的，都是刚换到这个模型后的第一张（含加载模型）；内存被别的程序占满时会慢很多。

三个模型都用 SAM 3.1 找衣物。两类模型的做法不同：

- **局部重绘（fill）**：SAM3 找到衣物 → 蒙版外扩 + 羽化 → 在蒙版里按描述重画 → 低强度再重画一遍补细节 → 按蒙版贴回原图。新衣服只能画在旧衣服的范围里，所以“变长”做不到。
- **指令编辑（edit）**：把“把 X 换成 Y，其他不变”写成一句指令，整张图重新生成，所以衣服可以变长、变款式。之后在原图和结果图上各找一次衣物，两块蒙版取并集，按它贴回原图。

两种做法贴回原图之后，蒙版以外的像素和原图相同，分辨率也是原图的。

## 运行

先确认 `config.json`（见下文）指对了 ComfyUI，然后：

- **网页**：双击 `run.bat`，浏览器会打开 http://127.0.0.1:7861 。也可以在本目录下运行 `python server.py`；加 `--no-browser` 不自动开浏览器，`--port 7870` 换端口。
- **命令行**：在本目录下运行 `python swap.py ...`，见下文。

文档里的 `python` 用哪个都行，只要是 3.9 以上；`run.bat` 会优先用旁边 `..\.venv` 里的那个，没有就用 PATH 里的 `python`。

ComfyUI 没开的话会自动在后台启动：网页版关掉窗口时一起关闭，命令行跑完自动关闭。已经开着的话直接用它，不会去关它。

缺模型文件时，网页上那个模型会标“缺模型文件”并显示下载命令，其他模型照常能用。

目前只在 Windows 11 上测试过。

### 关闭和清理

| 要做什么 | 怎么做 |
|---|---|
| 打开网页 | 双击 `run.bat` |
| 关闭 | 关掉 `run.bat` 的窗口，或者在窗口里按 Ctrl+C |
| 关闭在后台运行、没有窗口的 | 双击 `stop.bat`。只关换装网页和本程序启动的 ComfyUI；不是本程序启动的 ComfyUI 不会被关 |
| 改了代码、清理缓存后重启 | 双击 `clean_cache.bat` |

`clean_cache.bat` 做这几件事：

1. 和 `stop.bat` 一样，关掉网页和本程序启动的 ComfyUI，模型占的内存和显存随进程释放。
2. ComfyUI 还开着的话（它是先开的，别的程序可能也在用），不关它，只让它卸载模型、清空节点缓存。
3. 删临时文件：Python 的字节码缓存、ComfyUI 的预览图、后台启动 ComfyUI 时的日志。
4. 结果和上传的照片先问要不要删：`outputs\web`、`outputs\cli`、ComfyUI 的 `input\swap_app`。
5. 网页刚才开着的话，在新窗口里按原来的端口重新打开，改过的代码这时生效。

模型文件、代码、`models.json` 和 `config.json` 都不动。两个脚本都可以加 `--list`，只列出会做什么、不动手；`clean_cache.bat --outputs` 不询问直接删结果，`--no-restart` 清理完不重新打开。

改了什么要不要重启：

- `models.json`、`web\index.html`：不用重启，刷新浏览器就生效。
- `*.py`：网页要重启才生效，双击 `clean_cache.bat`；命令行每次运行都重新读代码。

网页是通过它自己的退出接口关掉的。加这两个脚本之前就开着的网页没有这个接口，要手动关一次窗口再打开。

## 网页怎么用

1. **选模型**。每个模型下面有一句说明；类型是“局部重绘”还是“指令编辑”决定了能不能把衣服改长。
2. **上传照片**：拖进去或点击选择。人物正面、衣服清楚的照片效果最好。
3. **选要换掉的衣物**：点 T 恤、衬衫、外套等，或者直接填英文；多个用逗号分隔，一次换几件。
4. **写新衣服的描述**（英文），或者点下面的常用描述。
5. 点 **开始换装**。不确定衣服能不能识别出来时，先点 **只看识别结果**，几秒钟后会被重画的区域标成红色。

完成后左右拖动图片对比前后，可以下载结果和“原图 | 蒙版 | 结果”的对比图。

- **对比不同模型**：点结果下面的“用这个种子换个模型再试”，再选另一个模型提交。跑过的结果排在页面底部，点一下就切换。
- **高级设置**：随机种子、识别阈值、蒙版外扩、羽化半径、步数；局部重绘类模型还有引导强度和细节修复强度，指令编辑类模型有“只改衣服区域”的开关（关掉则输出整张重新生成的图，约 1 百万像素）。步数等留空时用 `models.json` 里这个模型的默认值。
- **排队**：显卡一次只跑一个任务，多个任务按提交顺序排队。换模型之后的第一张要重新加载模型。
- **结果位置**：`outputs\web\<任务 id>\`，里面有上传的照片、蒙版、结果和对比图。ComfyUI 那边只留下上传的照片（它的 `input\swap_app\` 下），结果图不会在它的 `output` 里再存一份。
- **访问范围**：只监听本机（127.0.0.1），局域网里的其他设备访问不到。

## 命令行怎么用

```bat
rem 列出能选的模型，以及各自缺不缺文件
python swap.py --list

rem 用默认模型换上衣（examples\woman.jpg 是自带的示例照片）
python swap.py examples\woman.jpg --target t-shirt --prompt "a short-sleeve pastel pink silk blouse"

rem 换一个模型：短袖改长袖
python swap.py examples\woman.jpg --model klein --target t-shirt --prompt "a navy blue long-sleeved button-up shirt"

rem 同一张图、同一个种子，每个模型各换一遍，方便对比
python swap.py 照片.jpg --model all --seed 1 --target skirt --prompt "a knee-length red tartan pleated skirt"

rem 批量处理整个文件夹
python swap.py 照片目录 --model fill-dev --target jacket --prompt "a beige trench coat" --out 结果目录

rem 只看识别出的蒙版（几秒钟），用来调 --target 和 --threshold
python swap.py 照片.jpg --target jeans --mask-only
```

| 参数 | 默认值 | 作用 |
|---|---|---|
| `--model` | `models.json` 里的 `default` | 模型 id；多个用逗号分隔；`all` 表示全部可用的模型 |
| `--target` | clothes | 要换掉的衣物（英文）。越具体越准：t-shirt、shirt、jacket、dress、jeans、skirt。多个用逗号分隔；`leg:2` 表示这一类最多找 2 个 |
| `--prompt` | — | 新衣服的描述。英文效果最好 |
| `--out` | `outputs\cli` | 结果保存目录 |
| `--seed` | 随机 | 固定之后结果可以复现 |
| `--steps`、`--guidance`、`--refine` | 模型清单里的值 | 采样步数；引导强度和细节修复强度只对局部重绘类模型有用，`--refine 0` 跳过细节修复 |
| `--threshold` | 0.5 | SAM3 识别阈值，识别不到时调低 |
| `--grow` | 16 | 蒙版向外扩的像素数。新衣服比原来宽大时调大 |
| `--feather` | 24 | 羽化半径（1–31），越大边缘过渡越柔和。超过 `--grow` 的 1.5 倍时，旧衣服的边缘会开始透出来 |
| `--megapixels` | 1.0 | 重画时的画面大小（百万像素） |
| `--no-paste` | 关 | 指令编辑类模型：不贴回原图，直接输出整张重新生成的图 |
| `--mask-only` | 关 | 只输出识别出的蒙版 |
| `--export-workflow 路径` | — | 把工作流导出成 `路径_模型id.json`（API 格式），可以拖进 ComfyUI 的网页查看 |

每张图输出三个文件，文件名里带着模型 id：`*_result.png`（结果，原分辨率）、`*_compare.png`（原图 | 蒙版 | 结果）、`*_mask.png`（羽化后的蒙版）。结果 PNG 里存着生成它的工作流（API 格式），拖进 ComfyUI 的网页就能看到整张节点图。

## 模型清单：models.json

`models.json` 里有四部分：

- `default`：不指定模型时用哪个。
- `detector`：SAM3 的文件名（在 ComfyUI 的 `models\checkpoints\` 下）。
- `models`：能选的模型，每个模型一项。
- `files`：每个文件去哪里下载，`download.py` 用。

一个模型的写法：

```json
{
  "id": "onereward",
  "name": "OneReward",
  "kind": "fill",
  "about": "显示在网页上的一句说明",
  "unet": "flux.1-fill-dev-OneReward-transformer_fp8.safetensors",
  "weight_dtype": "default",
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

| 字段 | 含义 |
|---|---|
| `id`、`name`、`about` | 命令行里用的名字、显示的名字、一句说明 |
| `kind` | `fill`：FLUX.1 Fill 这类带蒙版输入的局部重绘模型；`edit`：FLUX 3 Image Klein 这类用参考图 + 指令的编辑模型 |
| `unet` | 扩散模型的文件名，在 `models\diffusion_models\` 下 |
| `weight_dtype` | 加载精度，原样传给 ComfyUI 的 UNETLoader：`default`、`fp8_e4m3fn` 等。不写就是 `default` |
| `text_encoders`、`clip_type` | 文本编码器的文件名（1 个或 2 个，在 `models\text_encoders\` 下）和它的类型（ComfyUI 的 CLIPLoader / DualCLIPLoader 里的 type） |
| `vae` | VAE 的文件名，在 `models\vae\` 下 |
| `sampler`、`scheduler`、`steps` | 采样器、调度器、默认步数 |
| `guidance` | FluxGuidance 的值；写 0 表示这个模型不用（蒸馏过的指令编辑模型） |
| `refine` | 细节修复强度，只对 `fill` 有用；0 表示不做 |

## 以后加新模型

分三种情况，改的地方一种比一种多。这里是要点；仓库里的 `docs\add-model.md` 有更细的步骤、节点编号表和两个完整的例子（这个目录单独拷走时没有那份文档，照下面的清单也能做）。

### 1. 同类模型：只改 models.json，不改代码

判断是不是同类，看它在 ComfyUI 里的官方用法（官方模板）用的是哪些节点：

- 属于 `fill`：架构和 FLUX.1 Fill 一样的模型，也就是 Fill dev 的其他精度、在它上面微调的版本。用的是 `UNETLoader` + `DualCLIPLoader` + `InpaintModelConditioning`。
- 属于 `edit`：用 `ReferenceMultiLatent` 把照片当参考图、用 `KSampler` 采样的指令编辑模型。FLUX 3 Image Klein 的未蒸馏版（`flux3-image-klein-base-int8-convrot.safetensors`，官方模板是 50 步）就是这样；这个没有实测。

步骤：

1. 把模型文件放进 ComfyUI 的 `models` 下对应的目录（扩散模型在 `diffusion_models`，文本编码器在 `text_encoders`，VAE 在 `vae`）。
2. 在 `models.json` 的 `models` 里照上面的格式加一项，`id` 不要和已有的重复。
3. 想让 `download.py` 能下载它，再在 `files` 里登记每个文件的仓库和路径。
4. 运行 `python swap.py --list`，看它是不是“可用”；网页刷新一下就能选。

例子：把 FLUX.1 Fill dev 按 fp8 加载，登记成另一个模型。文件是现成的，2026-12-13 实测只加了这一项、没改代码，换装那一步 78 秒。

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

### 2. 做法一样、细节不同：改 pipeline.py 里的一个函数

| 不一样的地方 | 改哪里 |
|---|---|
| 采样器、调度器、步数、引导强度、细节修复强度 | 不用改代码，都是 `models.json` 里的字段 |
| 加载方式：一体化的 checkpoint、三个文本编码器、要挂 LoRA、要加 `ModelSampling…` 之类的节点 | `model_nodes()`。三类加载节点都在这个函数里 |
| 要用真正的负面提示词、cfg 大于 1 | `fill_nodes()` / `edit_nodes()` 里写死的 `cfg=1.0`，以及 `model_nodes()` 里当负面条件用的 `ConditioningZeroOut` |
| 模型文件不在那三个目录里 | `needed_files()`，检查缺不缺文件和下载都靠它 |

### 3. 新的架构：在 pipeline.py 里加一种 kind

官方用法里出现了现有两种做法没有的节点，就是这种情况。按 ComfyUI v0.48.0 自带的模板核对过的例子：

| 模型 | 模板里和现有做法不同的节点 |
|---|---|
| Qwen-Image-2.1 | `TextEncodeQwenImage21`（照片直接交给文本编码节点）、`QwenImage21Cache`、`SamplerCustomAdvanced` |
| Qwen-Image-Edit 2511 | `TextEncodeQwenImageEditPlus`、`ModelSamplingAuraFlow`、`CFGNorm`，cfg 3 |
| Mage-Flow-Edit | `TextEncodeMageFlowEdit` |
| FLUX.2 klein | `ReferenceLatent`、`Flux2Scheduler`、`SamplerCustomAdvanced` |

先弄清楚它的节点图：在 ComfyUI 网页里打开它的官方模板，跑通之后用工作流菜单里的“导出（API）”存成 JSON，里面就是每个节点的类型和参数。可以和 `python swap.py 照片 --target t-shirt --prompt "..." --export-workflow x` 导出的现有工作流对照着看。

然后改这几处：

1. `pipeline.py`：照着 `edit_nodes()` 新写一个生成工作流的函数。输入和识别（`input_nodes()`）、蒙版外扩羽化（`mask_nodes()`）、存结果和对比图（`output_nodes()`）都可以原样用；整图重新生成的模型，贴回原图那一段直接调用 `paste_nodes()`。要自己写的只是“模型怎么拿到照片和文字、怎么采样”那一段。
2. `pipeline.py` 的 `build_nodes()`：让新的 kind 走新函数。
3. `pipeline.py` 的 `load_models()`：允许的 kind（`("fill", "edit")`）和必填的字段都写在里面，把新的加进去。
4. `pipeline.py` 的 `needed_files()` 和 `check_model()`：它要哪些文件、哪些节点。写上节点名，ComfyUI 版本太旧时会直接提示。
5. `pipeline.py` 的 `check_request()` 和 `swap_one()`、`server.py` 的 `process()`：这三处用 `kind == "edit"` / `kind == "fill"` 判断“描述会不会被写成一句指令”和“要不要在结果图上再识别一次衣物”。新的 kind 也是指令编辑的话，把判断改成也包含它。
6. 显示的名字：`swap.py` 的 `KIND_NAMES`，`web\index.html` 开头的 `KIND` 和 `NOTE`。网页上只给某一类模型看的选项是带 `data-kind` 属性的那几个元素。

改完先用命令行试：`python swap.py examples\woman.jpg --model 新的id --target skirt --prompt "..."`，命令行每次运行都重新读代码。网页要双击 `clean_cache.bat` 重启才用上新代码。

## 下载模型：download.py

```bat
python download.py --list        每个模型要哪些文件、有没有
python download.py onereward     下载这个模型还缺的文件（SAM3 也算在内）
python download.py all           下载全部模型还缺的文件
```

- 按 ModelScope → hf-mirror → Hugging Face 的顺序找能用的源，下载完用官方的 sha256 校验，通过了才放进 ComfyUI 的 models 目录。中断后重新运行会接着下。
- 放到哪里：ComfyUI 开着时直接问它；没开时按 `config.json` 找；也可以用 `--models-dir` 指定。
- FLUX 3 Image Klein 的仓库要登录申请（FLUX Kommunity License）：先用自己的账号在 https://www.modelscope.cn/models/black-forest-labs/flux-3-image-klein-comfy 申请访问，批准后在 https://www.modelscope.cn/my/myaccesstoken 复制访问令牌，`set MODELSCOPE_API_TOKEN=你的访问令牌` 之后再运行。

## 连哪个 ComfyUI：config.json

| 字段 | 默认 | 含义 |
|---|---|---|
| `comfy_url` | `http://127.0.0.1:8188` | ComfyUI 的地址。这个地址上已经有 ComfyUI 在运行时，下面三项用不到 |
| `comfy_dir` | 空 | ComfyUI 的目录（里面有 `main.py`），写绝对路径或相对本目录的路径。留空时依次找 `..\ComfyUI` 和 `.\ComfyUI` |
| `comfy_python` | 空 | 运行 ComfyUI 的 Python。留空时在 ComfyUI 旁边找 `.venv`、`venv`、`python_embeded` |
| `comfy_args` | `[]` | 启动 ComfyUI 时附加的参数 |
| `port` | 7861 | 网页的端口 |

JSON 里的路径要用 `/` 或者 `\\`，比如 `"comfy_dir": "D:/ComfyUI"`。

把这个目录拷到别处用：在 `config.json` 里填上 `comfy_dir`（和 `comfy_python`），或者先把 ComfyUI 开着。需要的 ComfyUI 版本：自带 `SAM3_Detect` 和 `ReferenceMultiLatent` 节点的版本，本程序在 v0.48.0 上测试；不需要装任何自定义节点。

## 文件

| 文件 | 说明 |
|---|---|
| `models.json` | 模型清单：能选哪些模型、各用哪些文件和参数、去哪里下载 |
| `config.json` | 连哪个 ComfyUI、网页端口 |
| `pipeline.py` | 换装流水线：读模型清单、两类模型各自的工作流、内容检查、处理一张图 |
| `client.py` | 和 ComfyUI 通信：提交工作流、传图片、取结果、启动和关闭 ComfyUI |
| `swap.py` | 命令行入口 |
| `server.py`、`web\index.html`、`run.bat` | 网页的后端、页面和启动脚本 |
| `stop.py`、`stop.bat` | 关掉网页和本程序启动的 ComfyUI，包括留在后台、没有窗口的。加 `--list` 只列出不关闭 |
| `clean_cache.py`、`clean_cache.bat` | 清理缓存并重启：关服务、让还开着的 ComfyUI 卸载模型、删临时文件，可选删结果和上传的照片，再重新打开网页 |
| `download.py` | 下载模型文件 |
| `examples\` | 示例照片 `woman.jpg`（FLUX 生成的虚构人物）和上面那张三个模型的对比图 |
| `outputs\` | 结果（网页的在 `web\`，命令行的在 `cli\`）、后台启动 ComfyUI 时的日志和进程号记录。运行时才生成 |

## 注意事项

- **内容限制**：这里改的是真人照片。描述里要求裸露、脱衣、透视、内衣、带性暗示或涉及未成年人的请求会被拒绝，命令行和网页都一样；其他服装都可以，包括泳装。
- **照片授权**：只处理你有权使用的照片。用别人的照片换装，要先得到对方同意。
- **许可**：FLUX.1 Fill dev 是非商用许可；OneReward 是 CC BY-NC 4.0；FLUX 3 Image Klein 是 FLUX Kommunity License，具体条款以模型页为准。
- **描述用英文**：SAM3 只认英文的衣物名。指令编辑类模型能看懂中文描述，但在结果图上找新衣服时用的还是这句描述，所以英文更稳。
