# 如何给视频换装、图生视频换模型

> “图生视频 · 官方模型”这一页（`demos/video.py`）不用看这份文档：一个模型一段，照着文件开头的说明注释掉或照抄一段就行。这里讲的是视频换装（`demos/vswap.py`）和旧的图生视频页（根目录的 `i2v.py`）。

网页 Demo（`run_demo.bat`，http://127.0.0.1:7860 ）里有两个标签页可以选模型：视频换装（`/vswap/`）和图生视频（`/i2v/`）。两边的模型都写在一张叫 `MODELS` 的表里，换默认模型、加新模型都是改这张表。

照片换装程序 `app\` 的模型不在这里，怎么加见 [`add-model.md`](add-model.md)。

文中标了“实测”的，是 2026-12 在这台机器上（RTX 4090 Laptop 16GB 显存、64GB 内存）跑过的；标了“没有实测”的，只核对过代码。

## 改哪个文件

| 标签页 | 文件 | 现在的模型（第一个是默认） |
|---|---|---|
| 视频换装 `/vswap/` | `demos\vswap.py` | `mega` Wan2.2 Rapid Mega v12；`14b` Wan2.1 VACE 14B；`1.3b` Wan2.1 VACE 1.3B |
| 图生视频 `/i2v/` | 根目录的 `i2v.py`。网页和命令行共用它，`demos\i2v.py` 只是网页那一层，不用改 | `wan22` 官方 Wan2.2 I2V + 4 步 LoRA；`mega` Mega v12；`wan22-full` 官方原版 20 步；`h3` MiniMax H3 + 8 步 LoRA；`h3-full` H3 原版 20 步 |

两个文件里要看的是这几处，都在文件开头，搜名字就能找到：

| 名字 | 是什么 |
|---|---|
| `MODELS` | 模型表，顺序就是页面上按钮的顺序 |
| `FETCH` | 每个文件从哪里下载，格式是 `文件名: "仓库 仓库里的路径 ComfyUI\models下的目录"`。页面上缺文件时显示的下载命令就是用它拼出来的 |
| `TEXT_ENCODER`、`VAE` | 分开加载的模型共用的文本编码器（umt5）和 VAE |
| `SAM3`（只在 `vswap.py`） | 找衣服用的 SAM3.1，所有模型共用 |
| `HIGH`、`LOW`、`LORA_HIGH`、`LORA_LOW`（只在 `i2v.py`） | 官方图生视频那一对模型，和它们的 4 步加速 LoRA |

什么时候要重启：

- 改了 `MODELS` 或 `FETCH`：重启 `run_demo.bat`。Demo 只在启动时读一次。
- 只是下载了缺的文件：不用重启，刷新页面就行。ComfyUI 每次都会重新列模型目录。
- 命令行 `i2v.py` 每次运行都重新读文件，不用重启。

切换模型时不用手动清显存。视频换装每次在找衣服和生成之间、图生视频在换了模型时，都会先让 ComfyUI 卸掉上一套模型。

## 换默认模型

页面打开时，默认选 `MODELS` 里第一个文件齐全的模型；命令行默认用第一个。所以换默认就是把那一项整段剪切到最前面。比如让视频换装默认用 VACE 14B：

```python
MODELS = {  # 页面上可选的模型，第一个是默认
    "14b": {
        ...
    },
    "mega": {
        ...
    },
    "1.3b": {
        ...
    },
}
```

只是临时换的话不用改代码：页面上点另一个按钮；命令行加 `--model 名字`。名字就是 `MODELS` 里的英文 key，比如 `--model mega`。

## 视频换装：每一项的写法

按模型文件的样子分两种：

| 字段 | 一体化文件（像 `mega`） | 分开的文件（像 `14b`、`1.3b`） |
|---|---|---|
| `label` | 按钮上的名字 | 同左 |
| `ckpt` | 文件名，放在 `ComfyUI\models\checkpoints\` | 不写 |
| `unet` | 不写 | 文件名，放在 `ComfyUI\models\diffusion_models\` |
| `weight_dtype` | 不写 | 加载精度。`default` 按文件本身的精度；`fp8_e4m3fn` 加载时转成 fp8，34.7GB 的 14B fp16 文件要这样才放得下 |
| `lora` | `None`，加速 LoRA 已经合在文件里 | `("LoRA 文件名", 强度)`，文件放在 `loras\`；不用 LoRA 写 `None` |
| `steps` | 默认步数，页面上可以临时改（1–50） | 同左 |
| `cfg`、`shift` | cfg、采样偏移 | 同左 |
| `sampler`、`scheduler` | 采样器、调度器，填 ComfyUI 里 `KSampler` 的选项名 | 同左 |
| `resolutions` | 可选的分辨率：`("480p",)` 或 `("480p", "720p")` | 同左 |
| `eta` | 按钮上显示的预计用时，只是文字 | 同左 |

一体化文件自带文本编码器和 VAE；分开的文件用文件开头的 `TEXT_ENCODER`、`VAE`。

这些字段在 `build_nodes()` 里接成工作流：

1. `ckpt` 用 `CheckpointLoaderSimple` 加载；`unet` 用 `UNETLoader` 加载，有 `lora` 再接 `LoraLoaderModelOnly`。
2. 然后经过 `ModelSamplingSD3`（用 `shift`）和 `WanVaceToVideo`。
3. 最后是 `KSampler`（用 `steps`、`cfg`、`sampler`、`scheduler`）。

`weight_dtype` 别用 `fp8_e4m3fn_fast`。官方模板写的是它，但在 ComfyUI v0.48 里每次矩阵乘都会报错，再退回普通算法，不会更快（实测）。

**只能用带 VACE 的模型。**
- 换装的做法是把衣服区域涂成灰色当作“控制视频”，让 VACE 按遮罩重画（原理见 [`html/video-swap.html`](../html/video-swap.html)）。
- 所以模型必须带 VACE：Wan2.1 VACE、Wan2.2 Fun VACE，或者 Mega 这种合进了 VACE 的。
- 不带 VACE 的 Wan 模型看不到原视频和遮罩，画出来的衣服会和原视频对不上（没有实测）。
- 确认方法：加载时看 ComfyUI 的控制台，带 VACE 的会打印 `Requested to load WAN21_Vace`。Mega 和 VACE 14B 都是这样。

## 图生视频：每一项的写法

也分两种：

| 字段 | 一对模型（像 `wan22`、`wan22-full`） | 一体化文件（像 `mega`） |
|---|---|---|
| `label`、`short` | 按钮上的名字；历史记录里用的短名字 | 同左 |
| `note` | 选中这个模型时，页面上显示的说明 | 同左 |
| `unets` | `(高噪声模型, 低噪声模型)` 两个文件名，放在 `diffusion_models\` | 不写 |
| `loras` | `(高噪声 LoRA, 低噪声 LoRA)`，放在 `loras\`，强度固定是 1.0；不用 LoRA 写 `None` | 不写 |
| `ckpt` | 不写 | 文件名，放在 `checkpoints\` |
| `negative` | 可选，反向描述。cfg 大于 1 才起作用；`wan22-full` 用的是官方模板那句 `NEGATIVE` | 同左 |
| `steps` | 默认步数，页面上可以临时改（2–40） | 同左 |
| `cfg`、`sampler`、`scheduler`、`shift` | 和视频换装一样 | 同左 |
| `resolutions` | 可选的分辨率 | 同左 |
| `eta`、`load` | 页面上的预计用时：模型已经加载时 / 要先加载模型时 | 同左 |

两种的工作流不一样：

- **一对模型**（`moe_nodes()`）：
  - Wan2.2 A14B 的图生视频分成高噪声、低噪声两个模型，用两个 `KSamplerAdvanced` 接力。
  - 高噪声模型跑前一半步数（`steps // 2`），定构图和动作；低噪声模型跑后一半，补细节。所以步数至少是 2。
  - 照片用 `WanImageToVideo` 编码进条件。
  - 这种只适合同样分成一对的 Wan2.2 A14B 图生视频模型。单个文件的图生视频模型（比如 Wan2.1 I2V 14B、Wan2.2 5B）结构不同，要改代码才能用。
- **一体化文件**（`vace_nodes()`）：走 VACE，把照片当作只有 1 帧的控制视频。所以这个文件也必须带 VACE。

还有第三种：MiniMax H3（`h3`、`h3-full`，工作流在 `h3_nodes()`，和官方模板 `video_minimax_h3_i2v` 一样）。

- 写 `"kind": "h3"`、`"unet"`（主模型）、`"lora"`（加速 LoRA 或 `None`）。文本编码器和两个 VAE 用文件开头的 `H3_TEXT_ENCODER`、`H3_VIDEO_VAE`、`H3_AUDIO_VAE`。
- 再写 `"fps": 24` 和 `"multiple": 32`：H3 是每秒 24 帧、宽高取 32 的倍数，帧数按 17k+5 算。不写的时候按 Wan 的 16 帧/秒、16 的倍数。
- 它会同时生成声音，`CreateVideo` 会把声音一起写进 mp4。

## 加新模型的步骤

1. **先查这个模型该怎么用。**
   - 看模型页（Hugging Face 或 ModelScope 上的说明）：作者推荐的步数、cfg、采样器和 shift。
   - 看 ComfyUI 自带的官方模板：在 `.venv\Lib\site-packages\comfyui_workflow_templates_json\templates\`，里面有节点、参数和模型文件的下载地址。和这两个页面最接近的是：
     - `video_wan_vace_inpainting.json`（视频换装）；
     - `video_wan2_2_14B_i2v.json`（图生视频）。
2. **下载文件**，放进对应的目录：

   ```bat
   .venv\Scripts\python.exe fetch_model.py <仓库> <仓库里的路径> <ComfyUI\models下的目录>
   ```

   它按 ModelScope、hf-mirror、Hugging Face 的顺序试，下载完核对 sha256；断了重跑会接着下。
3. **在 `MODELS` 里复制最像的一项**，改 key 和字段。key 用英文，不能和别的重复。
4. **在 `FETCH` 里加上新文件**，照着已有的格式写。
5. **重启 `run_demo.bat`**，按下面“验证”一节检查。

## 只改表不够的情况

下面这些情况在 `MODELS` 里写不下，要改代码：

| 页面 | 情况 | 要改哪里 |
|---|---|---|
| 视频换装 | 新模型要用别的文本编码器或 VAE | `TEXT_ENCODER`、`VAE` 是所有模型共用的。要给这一项加字段，再改 `required()` 和 `build_nodes()` 里加载它们的地方 |
| 视频换装 | 要叠几个 LoRA | `lora` 只能写一个，要改 `required()` 和 `build_nodes()` |
| 视频换装 | 模型是高噪声 / 低噪声一对 | 视频换装只有一个采样器，要照 `i2v.py` 的 `moe_nodes()` 改 `build_nodes()` |
| 视频换装 | 帧率不是 16，或者一次要超过 5 秒 | `FPS`、`MAX_SECONDS` 是所有模型共用的 |
| 图生视频 | 单个文件的图生视频模型 | 要照 `moe_nodes()` 新写一个函数，再在 `build_nodes()` 里按字段选用 |
| 图生视频 | LoRA 强度不是 1.0 | 强度写死在 `moe_nodes()` 里 |
| 两个都有 | GGUF 格式的模型 | 插件 ComfyUI-GGUF 已经装在 `ComfyUI\custom_nodes\ComfyUI-GGUF`（2026-12-20）。但两个页面加载模型用的还是自带的 `UNETLoader`，要换成插件的 `UnetLoaderGGUF` 才能用 |
| 两个都有 | 别的要插件才能加载的模型 | 这个项目只用自带节点，要先装插件再改代码 |

## 例子

### 例 1：视频换装加一个更快的“VACE 14B · lightx2v”

- 用 lightx2v 加速 LoRA 代替 CausVid，只要 4 步，默认的 CausVid 要 6 步。这个 LoRA 已经下载好了。
- 实测（2026-12-13，同一段 5 秒视频，480p）：
  - 采样 134 秒，CausVid 6 步是 217 秒。
  - 描述跟得差一点：要求“扣好扣子”，它画成了敞开的领口。两次用的种子不同，不算定论。

在 `MODELS` 里 `"14b"` 那一项后面加：

```python
    "14b-lightx2v": {
        "label": "VACE 14B · lightx2v",
        "unet": "wan2.1_vace_14B_fp16.safetensors",
        "weight_dtype": "fp8_e4m3fn",
        "lora": ("lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank64_bf16.safetensors", 1.0), "steps": 4, "cfg": 1.0,
        "shift": 5.0, "sampler": "uni_pc", "scheduler": "simple",
        "resolutions": ("480p", "720p"),
        "eta": "480p 约 3–4 分钟",    # 估计：比 CausVid 6 步少 1 分多钟
    },
```

在 `FETCH` 里加：

```python
    "lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank64_bf16.safetensors":
        "Kijai/WanVideo_comfy Lightx2v/lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank64_bf16.safetensors loras",
```

这一项本身没有在页面上跑过。当时的设置相同，但是用脚本直接跑的。

### 例 2：图生视频加一对新的高噪声 / 低噪声模型

比如以后有了新版的 Wan2.2 A14B 图生视频模型。把两个文件放进 `diffusion_models\`，然后在 `MODELS` 里加：

```python
    "新名字": {
        "label": "按钮上的名字", "short": "短名字",
        "note": "选中时显示的说明",
        "unets": ("高噪声模型.safetensors", "低噪声模型.safetensors"),
        "loras": (LORA_HIGH, LORA_LOW),   # 同一个底模的模型通常可以接着用这两个 4 步 LoRA；已经合并了加速的写 None
        "steps": 4, "cfg": 1.0, "sampler": "euler", "scheduler": "simple", "shift": 5.0,   # 按作者推荐的改
        "resolutions": ("480p",),
        "eta": "5 秒的视频约 X 分钟", "load": "先加载两个模型，5 秒的视频约 X 分钟",
    },
```

`FETCH` 里给两个新文件各加一行。

## 验证

1. 重启 `run_demo.bat`。哪个模型缺文件，控制台会打印“××× 缺模型文件（页面上有下载命令）”。
2. 打开页面，看新按钮：
   - 正常的按钮下面写着预计用时；
   - 灰色、写着“缺模型文件”的，页面上有下载命令。下载完刷新页面就能选。
3. 先跑一段短的：
   - 图生视频：“视频长度”填 1 秒。
   - 视频换装：先点“只看识别结果”，这一步用不到生成模型。没问题再把“截 _ 秒”改成 1–2 秒，点“开始换装”。
4. 看 ComfyUI 的控制台：`Requested to load ...` 那几行是实际加载的模型。结果下面显示的模型名就是 `label`。
5. 图生视频还可以用命令行导出工作流，看节点接得对不对：

   ```bat
   .venv\Scripts\python.exe i2v.py 图片 --prompt "..." --model 新名字 --seconds 1 --export-workflow workflows\x
   ```

   会得到 `workflows\x_api.json`。导出之后它还会照常生成。

## 常见问题

| 现象 | 原因和办法 |
|---|---|
| 按钮是灰的，写着“缺模型文件” | 文件不在对应的目录，或者文件名和 `MODELS` 里的不一样（要一字不差，包括扩展名）。`ckpt` 放 `checkpoints\`，`unet` / `unets` 放 `diffusion_models\`，LoRA 放 `loras\` |
| 页面提示“读不到模型列表”或“连不上 Demo” | Demo 没在运行；或者有个文件缺了、`FETCH` 里又没有它，拼下载命令时出错。在 `FETCH` 里补上这一项 |
| 改了 `MODELS`，页面没变化 | 没重启 `run_demo.bat` |
| 画面发糊、全是噪点或者颜色明显不对 | 多半是采样设置和模型不配。加速版（合并了或者加了 lightx2v、CausVid、rCM 这类 LoRA）用 cfg 1、4–8 步；不加速的原版要 20 步以上、cfg 3.5–6，慢 6–8 倍（实测）。先照作者推荐的填 |
| 视频换装换出来的衣服和原视频对不上 | 模型不带 VACE，见上面“只能用带 VACE 的模型” |

## 相关

- [`html/video-swap.html`](../html/video-swap.html)：视频换装的原理
- [`html/vswap-compare.html`](../html/vswap-compare.html)、[`html/i2v-compare.html`](../html/i2v-compare.html)：两个页面上模型的对比结果
- [`add-model.md`](add-model.md)：给照片换装程序 `app\` 加模型
- [`new-demo.md`](new-demo.md)：新建一个网页 Demo
