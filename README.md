# comfyui_study：基于 ComfyUI 的全自动 AI 换装

上传一张人物照片，写一句新衣服的描述，自动换装。整个流程是：

1. SAM3 识别衣物
2. 蒙版外扩 + 羽化
3. FLUX.1 Fill 局部重绘
4. 细节修复，贴回原图

全部用 ComfyUI 自带的节点，不需要装插件，在本机运行。提供两种用法：**网页 Demo**（拖进照片、点一下）和**命令行**（可以批量处理）。

网页 Demo 里另外还有六个页面：
- **指令编辑**（FLUX 3 Image Klein）：上传照片，用一句话说怎么改。能把短袖改成长袖、短裙改成长裙。
- **局部重绘**（OneReward）：自己涂出要改的区域，或者往四周扩图。
- **视频换装**（VACE，默认 Wan2.2 Mega v12）：换掉视频里人物身上的衣服。
- **图生视频**（Wan2.2 官方 I2V / Rapid Mega）：一张图加一句动作描述，生成 5 秒视频。
- **图生视频 · 官方模型**：LTX-2.5、MiniMax H3、Wan2.2 放在同一页，点按钮切换；前两个连声音一起生成。
- **文生图**（FLUX.1）。

![T 恤换成红黑格子衬衫：原图 | 蒙版 | 结果](examples/clothes_swap/person_t-shirt_a-short-sleeve-red_compare.png)

## 效果

每张图从左到右是：原图 | 识别出并羽化后的蒙版 | 结果。只有衣服变了，脸、背景和其他衣物的像素和原图完全一样。示例里的人物都是用 FLUX 生成的虚构人物。

| 换上衣 | 换裙子 | 两次接着换（先换上衣，再换裙子） |
|---|---|---|
| ![](examples/clothes_swap/woman_t-shirt_a-short-sleeve-pastel_compare.png) | ![](examples/clothes_swap/woman_skirt_a-knee-length-red_compare.png) | ![](examples/clothes_swap/woman_t-shirt_a-short-sleeve-pastel_result_skirt_a-knee-length-beige_compare.png) |
| T 恤 → 粉色丝质衬衫 | 黑色半身裙 → 格纹百褶裙 | 粉衬衫的结果上，裙子 → 亚麻 A 字裙 |

更多示例（夏威夷花衬衫、卡其裤等）在 [`examples/clothes_swap/`](examples/clothes_swap/)。

## 快速开始

需要：

- Windows 10/11（目前只在 Windows 11 上测试过）
- NVIDIA 显卡，驱动 ≥ 580。实测用的是 RTX 4090 Laptop 16GB
- 内存建议 64GB，换装用到的模型要在内存里常驻约 33GB
- 约 40GB 磁盘空间
- [git](https://git-scm.com/) 和 [uv](https://docs.astral.sh/uv/)

### 1. 安装

```bat
git clone --recursive https://github.com/killinux/comfyui_study.git
cd comfyui_study
uv venv .venv --python 3.13
uv pip install --python .venv\Scripts\python.exe torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
uv pip install --python .venv\Scripts\python.exe -r ComfyUI\requirements.txt -r ComfyUI\manager_requirements.txt
```

- `ComfyUI` 是 git 子模块，固定在 v0.48.0（35415ae）。
- 国内网络下，最后一条命令可以加上 `--index-url https://mirrors.cloud.tencent.com/pypi/simple`。

### 2. 下载模型（共约 33GB）

```bat
.venv\Scripts\python.exe fetch_model.py Comfy-Org/flux1-dev split_files/diffusion_models/flux1-fill-dev.safetensors diffusion_models
.venv\Scripts\python.exe fetch_model.py comfyanonymous/flux_text_encoders t5xxl_fp16.safetensors text_encoders
.venv\Scripts\python.exe fetch_model.py comfyanonymous/flux_text_encoders clip_l.safetensors text_encoders
.venv\Scripts\python.exe fetch_model.py Comfy-Org/Lumina_Image_2.0_Repackaged split_files/vae/ae.safetensors vae
.venv\Scripts\python.exe fetch_model.py Comfy-Org/sam3.1 checkpoints/sam3.1_multiplex_fp16.safetensors checkpoints
```

`fetch_model.py` 的下载方式：

- 按 ModelScope → hf-mirror → Hugging Face 的顺序找最快的源。
- 下载完用 Hugging Face 官方的 sha256 校验，校验通过才放进 `ComfyUI\models\` 下面。
- 中断后重新运行会接着下载。
- 要登录申请的仓库（比如 FLUX 3 Image Klein），不登录时 Hugging Face 会隐藏 sha256，ModelScope 也不给下载：
  - 先在 ModelScope 的模型页申请访问。
  - 批准后，把访问令牌设成环境变量 `MODELSCOPE_API_TOKEN` 再运行：`set MODELSCOPE_API_TOKEN=你的令牌`。
  - 这种情况下改用 ModelScope 的 sha256 校验，并核对文件大小和 Hugging Face 一致。

| 模型 | 大小 | 作用 |
|---|---|---|
| FLUX.1 Fill [dev]（Black Forest Labs） | 23.8GB | 局部重绘：在蒙版里画出新衣服 |
| T5-XXL + CLIP-L | 9.8GB + 0.25GB | 把衣服描述转成 FLUX 能理解的向量 |
| FLUX VAE | 0.34GB | 像素图和潜空间之间的转换 |
| SAM 3.1（Meta） | 1.7GB | 按英文词在图里找出衣物 |

### 3. 启动网页 Demo

双击 `run_demo.bat`，浏览器会自动打开 http://127.0.0.1:7860 。几个 Demo 在同一个页面，用顶部的标签切换：

| 标签 | 地址 | 做什么 | 要的模型 |
|---|---|---|---|
| 指令编辑 · FLUX 3 Klein | http://127.0.0.1:7860/edit/ | 上传照片，用一句话说怎么改 | 见下文“指令编辑 Demo” |
| 局部重绘 · OneReward | http://127.0.0.1:7860/fill/ | 涂出要改的区域、写要画成什么；或者往四周扩图 | 见下文“局部重绘 Demo” |
| 换装 · FLUX.1 Fill | http://127.0.0.1:7860/swap/ | 上传照片，选衣物、写新衣服的描述 | 上面第 2 步的模型 |
| 视频换装 · Wan VACE | http://127.0.0.1:7860/vswap/ | 上传一段视频，选衣物、写新衣服的描述 | 见下文“视频换装 Demo” |
| 图生视频 · Wan2.2 | http://127.0.0.1:7860/i2v/ | 上传一张图，写一句动作描述，生成 5 秒视频 | 见下文“图生视频 Demo” |
| 图生视频 · 官方模型 | http://127.0.0.1:7860/video/ | 同上，LTX-2.5、H3、Wan2.2 任选，前两个带声音 | 见下文“图生视频 Demo（官方模型）” |
| 文生图 · FLUX.1 | http://127.0.0.1:7860/t2i/ | 写一句描述，生成一张图 | 见下文“文生图 Demo” |

某个 Demo 缺模型时，其他的照常能用；缺模型的那个在提交时会提示怎么下载。

### 启动和关闭

| 要做什么 | 怎么做 |
|---|---|
| 打开网页 Demo | 双击 `run_demo.bat`，会自动打开 http://127.0.0.1:7860 |
| 打开 ComfyUI 原生界面 | 双击 `run_comfyui.bat`，然后打开 http://127.0.0.1:8188 |
| 关闭用上面方式打开的 | 关掉对应的黑色窗口，或者在窗口里按 Ctrl+C |
| 关闭在后台运行、没有窗口的 | 双击 `stop_comfyui.bat`。只关本项目启动的 ComfyUI 和网页 Demo，不影响其他程序 |
| 改了代码、清理缓存后重启 | 双击 `clean_cache.bat`：关掉 ComfyUI 和网页 Demo（内存里的模型和缓存随之释放），删临时文件，问要不要删生成的图片，再把刚才开着的重新打开，改过的代码这时就生效了 |

两个可以同时开，共用同一个 ComfyUI：

- 先开 `run_comfyui.bat`，再开 `run_demo.bat`，Demo 会直接用已经开着的 ComfyUI。这时关掉 Demo 的窗口，ComfyUI 不会跟着关。
- 不先开 `run_comfyui.bat` 的话，ComfyUI 由 Demo 启动，关掉 Demo 的窗口时它也跟着关。
- 所有 Demo 共用一个显卡队列，任务按提交顺序一个一个跑。它们用的模型不同，轮流用时，每次切换后的第一张图要重新加载模型。

改了代码怎么生效：命令行每次运行都会重新读代码，直接跑就行；网页 Demo 要双击 `clean_cache.bat` 重启；只改了 `demos\web\` 下的页面的话，刷新浏览器就行。

## 换装 Demo 怎么用

打开 http://127.0.0.1:7860/swap/ ，或者点页面顶部的“换装”。

1. **上传照片**：拖进去或点击选择。人物正面、衣服清楚的照片效果最好。
2. **选要换掉的衣物**：点 T 恤、衬衫、外套、连衣裙、半身裙、牛仔裤、裤子，也可以在输入框里填英文。多个用逗号分隔，可以一次换几件，比如“T 恤 + 牛仔裤”。
3. **写新衣服的描述**（英文），或者点下面的常用描述，比如“红黑格子衬衫”。
4. 点 **开始换装**。不确定衣服能不能识别出来时，先点 **只看识别结果**：几秒钟后，会被重绘的区域会标成红色。

完成后，左右拖动图片可以对比换装前后，也可以下载结果。

- **高级设置：**
  - 随机种子：固定后可以复现同样的结果。
  - 识别阈值：识别不到时调低。
  - 蒙版外扩、羽化半径：控制边缘处理。
- **排队：** 显卡一次只跑一个任务，多个任务会排队。
- **启动和退出：** ComfyUI 没开时会自动启动，关掉 `run_demo.bat` 的窗口就全部退出。
- **结果位置：** 保存在 `outputs\web_demo\<任务 id>\`。
- **访问范围：** 只监听本机（127.0.0.1），局域网里的其他设备访问不到。

## 指令编辑 Demo（FLUX 3 Image Klein）

上传一张照片，用一句话说要改什么，FLUX 3 Image Klein 按这句话重新生成整张图。它不靠蒙版圈定范围，所以换装流水线做不到的“变长”它能做：

| T 恤 → 红黑格子短袖衬衫 | T 恤 → 藏青色长袖衬衫 | 短裙 → 及踝百褶长裙 |
|---|---|---|
| ![](examples/flux3_klein/person_plaid_compare.jpg) | ![](examples/flux3_klein/person_longsleeve_compare.jpg) | ![](examples/flux3_klein/woman_maxiskirt_compare.jpg) |

每张图左边是原图，右边是结果。用的是 16 步、随机种子 42，提示词写的是“把什么换成什么，其他保持不变”。

**先下载模型（共约 11GB）。** 这个仓库要登录申请：

1. 用自己的账号打开 https://www.modelscope.cn/models/black-forest-labs/flux-3-image-klein-comfy ，申请访问（FLUX Kommunity License）。
2. 批准后，在 https://www.modelscope.cn/my/myaccesstoken 复制访问令牌。
3. 运行：

```bat
set MODELSCOPE_API_TOKEN=你的访问令牌
.venv\Scripts\python.exe fetch_model.py black-forest-labs/flux-3-image-klein-comfy diffusion_models/flux3-image-klein-int8-convrot.safetensors diffusion_models
.venv\Scripts\python.exe fetch_model.py black-forest-labs/flux-3-image-klein-comfy text_encoders/qwen3vl_4b_int8_convrot.safetensors text_encoders
.venv\Scripts\python.exe fetch_model.py black-forest-labs/flux-3-image-klein-comfy vae/flux2-vae.safetensors vae
```

**用法：** 打开 http://127.0.0.1:7860/edit/ （`run_demo.bat` 默认打开的就是这一页）。

1. 上传照片。
2. 写要怎么改，中文、英文都可以，比如“把白色 T 恤换成红黑格子的短袖衬衫，其他保持不变”。也可以点下面的示例：换衣服、短袖改长袖、短裙改长裙、换背景、变成水彩画。
3. 点 **开始编辑**。完成后左右拖动图片对比前后，也可以下载结果。

- **高级设置：** 步数（默认 16）、画面大小（默认约 1 百万像素，越大越清楚也越慢）、随机种子。
- **速度：** 模型加载好以后每张约 11 秒；第一张要先读约 11GB 模型，实测连加载 26 秒。显存最多用到约 11.7GB。
- **整张图都会重新生成。** 脸、背景这些没让改的地方肉眼一般看不出变化，但不保证逐像素不变。结果是约 1 百万像素的图，不是原图的分辨率。
- **结果位置：** `outputs\edit_demo\<任务 id>\`，里面有上传的照片、`before.png`（缩放裁切成和结果一样大的原图）和 `result.png`。
- **有内容限制：** 要求裸露、脱衣、透视、内衣、带性暗示或涉及未成年人的请求会被拒绝。
- **工作流：** 节点和参数取自 ComfyUI 自带的模板“FLUX 3 Image Klein 蒸馏版：图像编辑”（`image_flux3_klein_distilled_image_edit`），代码在 `demos\edit.py`。模板里可选的提示词扩写模型没有用。

## 局部重绘 Demo（OneReward）

自己用画笔涂出要改的区域，写一句要画成什么；或者把照片往四周扩。模型是 OneReward：字节跳动在 FLUX.1 Fill dev 上用人类偏好做强化学习微调的版本，局部重绘、扩图的效果比原版好。和指令编辑不同，它只重画涂到的地方，其他像素和原图完全一样。

**先下载模型（11.9GB）。** 不用登录；文本编码器和 VAE 跟换装流水线共用，已经下过就不用再下：

```bat
.venv\Scripts\python.exe fetch_model.py Comfy-Org/OneReward_repackaged split_files/diffusion_models/flux.1-fill-dev-OneReward-transformer_fp8.safetensors diffusion_models
```

**用法：** 打开 http://127.0.0.1:7860/fill/ ，或者点页面顶部的“局部重绘”。

- **局部重绘：** 上传照片，用画笔在照片上涂出要改的地方（可以调画笔大小，用橡皮擦改），写要画成什么，中文、英文都可以，也可以点示例（衣服、墨镜、草帽、写字的木牌等），然后点 **开始重绘**。完成后左右拖动对比前后。
- **扩图：** 切到“扩图”，设置上下左右各扩多少像素（照片上的棋盘格就是要补画的部分），描述可以不写，点 **开始扩图**。结果里的虚线框是原图的位置。
- **高级设置：** 步数（默认 20）、引导强度（默认 30）、随机种子，默认值取自官方模板。
- **分辨率：** 照片先缩到约 100 万像素再生成。局部重绘的结果放大回原图尺寸，再按涂抹区域（边缘扩几个像素并羽化）贴回原图；扩图的结果是约 100 万像素的原图加上扩出来的部分。
- **结果位置：** `outputs\fill_demo\<任务 id>\`，里面有上传的照片、`mask.png`（涂抹区域）和 `result.png`。
- **有内容限制：** 要求裸露、脱衣、透视、内衣、带性暗示或涉及未成年人的请求会被拒绝。
- **工作流：** 节点和参数取自 ComfyUI 自带的模板“OneReward”（`image_flux.1_fill_dev_OneReward`），代码在 `demos\fill.py`。模板里可选的“去除物体”LoRA 没有接：它会把涂掉的东西当作不存在，涂在人身上的衣服上就等于脱衣。
- **许可：** OneReward 是 CC BY-NC 4.0，只能非商用。

## 视频换装 Demo（VACE：Wan2.2 Mega / Wan2.1）

上传一段人物视频，选要换的衣物、写新衣服的描述，视频里的这件衣服就换掉了，人、动作、背景和声音保持原样。思路和图片换装一样（先识别衣服，再只重画衣服的区域），每一步换成了视频版：

1. **截取：** 从指定的秒数起截最多 5 秒，转成每秒 16 帧（Wan 训练用的帧率）、约 480p，原视频的声音一起截下来。
2. **识别：** SAM3 按文字在每一帧里找到并跟踪这件衣服（`SAM3_VideoTrack`），得到逐帧的蒙版。
3. **生成：** VACE 视频模型按描述重画蒙版里的区域。默认用 Wan2.2 Mega v12，也可以选 Wan2.1 VACE 14B 或 1.3B。它是视频模型，一次看到全部 81 帧，所以新衣服会跟着人动，前后帧一致。
4. **贴回：** 按羽化后的蒙版贴回原视频，衣服以外的像素不变，再配上原来的声音。

**先下载模型。**
- 三个模型下一个就能用。页面上缺文件的那个会显示下载命令，下完刷新页面就行。
- SAM3 跟换装流水线共用，下过就不用再下。
- Mega 一个文件里就有模型、文本编码器和 VAE，和图生视频共用同一个文件。
- Wan2.1 的 14B 和 1.3B 另外要下文本编码器和 VAE，这两个文件它们俩共用。

```bat
rem 默认：Wan2.2 Mega v12（23GB）
.venv\Scripts\python.exe fetch_model.py Phr00t/WAN2.2-14B-Rapid-AllInOne Mega-v12/wan2.2-rapid-mega-aio-v12.safetensors checkpoints
rem Wan2.1 VACE 14B / 1.3B 共用：文本编码器（6.7GB）和 VAE（0.25GB）
.venv\Scripts\python.exe fetch_model.py Comfy-Org/Wan_2.1_ComfyUI_repackaged split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors text_encoders
.venv\Scripts\python.exe fetch_model.py Comfy-Org/Wan_2.1_ComfyUI_repackaged split_files/vae/wan_2.1_vae.safetensors vae
rem VACE 14B（效果好）：模型 34.7GB，加速 LoRA 0.3GB
.venv\Scripts\python.exe fetch_model.py Comfy-Org/Wan_2.1_ComfyUI_repackaged split_files/diffusion_models/wan2.1_vace_14B_fp16.safetensors diffusion_models
.venv\Scripts\python.exe fetch_model.py Kijai/WanVideo_comfy Wan21_CausVid_14B_T2V_lora_rank32.safetensors loras
rem VACE 1.3B（小模型，快）：模型 4.3GB，加速 LoRA 0.1GB
.venv\Scripts\python.exe fetch_model.py Comfy-Org/Wan_2.1_ComfyUI_repackaged split_files/diffusion_models/wan2.1_vace_1.3B_fp16.safetensors diffusion_models
.venv\Scripts\python.exe fetch_model.py Kijai/WanVideo_comfy Wan21_CausVid_bidirect2_T2V_1_3B_lora_rank32.safetensors loras
```

**用法：** 打开 http://127.0.0.1:7860/vswap/ ，或者点页面顶部的“视频换装”。

1. 上传视频，设好从第几秒开始、截几秒（最长 5 秒）。可以先在播放器里拖到想要的位置，再点“用播放器当前位置”。
2. 选模型（默认 Wan2.2 Mega v12）、要换掉的衣物（英文，和换装 Demo 一样）、新衣服的描述（中英文都可以，也可以点示例）。
3. 建议先点 **只看识别结果**（约 40 秒）：灰色部分就是要重画的区域，看它是不是正好盖住衣服。满意了再点 **开始换装**。
4. 完成后可以切换四个视图：结果、左右对比、识别结果、截取的原视频；结果和对比视频都能下载。

- **速度（RTX 4090 Laptop，5 秒 480p 视频）：**
  - 只看识别：约 40 秒。
  - Mega：约 5–6 分钟，其中生成 282–309 秒，包括加载模型。
  - 14B：约 4.5 分钟，包括第一次加载模型，采样每步约 33 秒。
  - 1.3B：约 2.5 分钟。
  - Mega 和 14B 的衣服质感明显比 1.3B 真实。
  - 各个页面共用一块显卡，视频任务跑的时候，其他页面的任务要排队。
- **Mega 和 14B 的对比（2026-12-19）：** 用同一段视频、同一句描述（扣好扣子的短袖红黑大格子法兰绒衬衫），种子 42 和 7 各跑一次。
  - Mega 两次都画对了红黑大方格，画面稳定。种子 7 那次领口露出一点白 T 恤。
  - 14B 种子 42 画成了敞开的苏格兰格衬衫，格子还在闪：衣服区域相邻帧的变化是原视频的 1.9 倍，Mega 和原视频差不多。种子 7 那次 14B 画得很好。
  - Mega 每次慢约 1 分钟：作者推荐的 dpmpp_sde 采样器每步要算两次。
  - 结论：默认改用 Mega，14B 和 1.3B 还能在页面上选。下图每组上下两行，分别是第 1 秒和第 4 秒的局部放大。

  ![Mega 和 14B 的对比：每组从左到右是原视频、Wan2.1 VACE 14B、Wan2.2 Mega v12](examples/vswap/mega_vs_14b.jpg)
- **描述写清楚：** 比如只写 “plaid flannel shirt”，模型可能画成敞开的格子衬衫套在白 T 恤外面。想要整件就写 “buttoned-up …”。即使这样，14B 换个种子还是可能画成敞开的。
- **高级设置：** 随机种子、分辨率（Mega 和 14B 可选 720p，慢很多）、采样步数、识别阈值、蒙版外扩。
- **规格：** 结果是每秒 16 帧、约 480p（宽高按原视频比例，取 16 的倍数），不是原视频的规格。
- **局限：**
  - 和图片换装一样，新衣服只能画在识别出的范围里，短袖换长袖这类“变长”的改动做不到。
  - 一次最多 5 秒（VACE 一次生成 81 帧）。更长的视频要分段处理，目前没有做。
  - 衣服被手、包长时间挡住，或者人转身、走出画面时，有的帧可能识别不到；页面会显示在多少帧里找到了衣服，没找到的帧里衣服不会被换。
- **显存：** 识别完以后程序会让 ComfyUI 先把模型移出显存（主要是 SAM3），再开始生成。实测不这样做，VACE 采样会把 16GB 显存挤满，Windows 把放不下的部分挪到内存里，速度掉到几十分之一，看起来就像卡死。
- **结果位置：** `outputs\vswap_demo\<任务 id>\`，里面有上传的视频、`clip.mp4`（截取并转换后的原视频）、`control.mp4`（识别结果）、`mask.mp4`（黑白蒙版）、`result.mp4` 和 `compare.mp4`。
- **有内容限制：** 要求裸露、脱衣、透视、内衣、带性暗示或涉及未成年人的请求会被拒绝；描述成皮肤、“什么都不穿”也一样。
- **工作流：** 节点和参数取自 ComfyUI 自带的模板“Wan2.1 VACE 局部重绘”（`video_wan_vace_inpainting`），代码在 `demos\vswap.py`。和模板的区别：用 SAM3 视频跟踪代替逐帧识别，蒙版区涂灰色（和 VACE 原始实现一致，模板涂的是黑色），结果按蒙版贴回原视频。
  - 选 Mega 时，生成部分的模型加载换成一个 `CheckpointLoaderSimple`：模型、文本编码器、VAE 都从这一个文件取，加速 LoRA 也已经合并在里面。
  - 采样用作者推荐的设置：4 步、dpmpp_sde / beta、shift 8。
  - 识别、VACE 条件和贴回都不变。
- **许可：**
  - Wan2.1 VACE 是 Apache-2.0。
  - Wan2.1 的加速 LoRA 来自社区仓库 Kijai/WanVideo_comfy，仓库没有写许可。
  - Mega v12 的仓库写的是 Apache-2.0，但它混合了好几个社区模型和加速 LoRA，作者也已经停止维护。

**其他能做视频换装的模型（ComfyUI v0.48 都有官方模板，这里还没试）：**

| 模型 | 做法 | 大小 |
|---|---|---|
| Capybara v0.1（xgen-universe，MIT） | 指令式视频编辑：用一句话改视频，不用蒙版，所以不受“只能画在原来衣服范围里”的限制；底座是 HunyuanVideo 1.5 | 约 30GB（文本编码器用 fp8 版） |
| SCAIL-2（智谱 Z.ai，MIT） | 整个人替换：参考图里的人按原视频的动作重新生成，背景保留。可以先用指令编辑页面把第一帧的衣服改好，再拿它当参考图 | int8 约 27GB |
| Wan Animate 2（阿里） | 让参考图里的人照着驱动视频做动作 | int8 约 25GB |

专门做视频试衣的研究模型（MagicTryOn、CatV2TON、ViViD 等）要另装它们自己的代码，ComfyUI 没有自带。

## 文生图 Demo

除了换装，仓库里还有一个文生图的网页 Demo：写一句画面描述，生成一张图。它不接收照片，和换装流水线没有关系。

它用的是 FLUX.1 的“一体化 checkpoint”，也就是把扩散模型、文本编码器和 VAE 打包在一起的单个文件。社区里基于 FLUX.1 dev 微调的模型大多是这种格式。把文件放进 `ComfyUI\models\checkpoints\`，文件名里带 `flux` 就会出现在页面的模型列表里。官方的 FLUX.1 dev 也有这种格式（约 17GB）：

```bat
.venv\Scripts\python.exe fetch_model.py Comfy-Org/flux1-dev flux1-dev-fp8.safetensors checkpoints
```

用法：

1. 打开 http://127.0.0.1:7860/t2i/ ，或者点页面顶部的“文生图”。
2. 写画面描述（英文），或者点下面的示例。
3. 选画幅（竖图、横图、方图），点 **生成**。

- **高级设置：** 模型、步数、引导强度、随机种子。
- **结果位置：** 保存在 `outputs\t2i_demo\<任务 id>\`。
- **限制：** 涉及未成年人的描述会被拒绝。请只生成虚构的人物。
- **命令行版：** `.venv\Scripts\python.exe flux_demo.py "a lighthouse on a rocky coast at dusk"`，结果在 `outputs\flux_demo\`。

## 图生视频 Demo（Wan2.2 / MiniMax H3）

给一张图当第一帧，再用一句话描述接下来的动作，生成一段 5 秒的视频。有网页版和命令行版，两个用的是同一套工作流。整个流程只用 ComfyUI 自带的节点，不用装插件。

有五个模型 / 设置可以选：

| 选项 | 是什么 | 采样设置 | 5 秒视频用时 |
|---|---|---|---|
| **Wan2.2 I2V 官方 · 4 步**（`wan22`，默认） | Wan2.2 官方的图生视频模型：高噪、低噪两个 14B 模型接力，加 lightx2v 的 4 步加速 LoRA | 4 步、cfg 1、`euler / simple`、shift 5 | 约 1 分 40 秒 |
| **Wan2.2 Rapid Mega v12**（`mega`） | 社区合并模型 Phr00t/WAN2.2-14B-Rapid-AllInOne（SFW 版）：Wan2.2 + VACE + 加速 LoRA + 文本编码器 + VAE 打包成一个文件 | 4 步、cfg 1、`dpmpp_sde / beta`、shift 8 | 约 3 分半 |
| **Wan2.2 I2V 官方 · 原版 20 步**（`wan22-full`） | 同一对官方模型，不加速（官方模板的默认设置） | 20 步、cfg 3.5、`euler / simple`、shift 5 | 约 12 分 40 秒 |
| **MiniMax H3 官方 · 8 步**（`h3`） | MiniMax 官方开源模型（Comfy-Org/MiniMax-H3），画面和声音一起生成，每秒 24 帧；加 8 步加速 LoRA（官方模板 `video_minimax_h3_i2v` 打开 Lightning LoRA 时的设置） | 8 步、`res_multistep / simple`，没有 cfg | 约 2 分钟 |
| **MiniMax H3 官方 · 原版 20 步**（`h3-full`） | 同一个 H3，不加速（官方模板的默认设置） | 20 步、`res_multistep / simple` | 约 3 分钟 |

H3 的下载（共约 41GB，都在 Comfy-Org/MiniMax-H3，页面上缺哪个会显示对应的命令）：

```bat
.venv\Scripts\python.exe fetch_model.py Comfy-Org/MiniMax-H3 diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors diffusion_models
.venv\Scripts\python.exe fetch_model.py Comfy-Org/MiniMax-H3 loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors loras
.venv\Scripts\python.exe fetch_model.py Comfy-Org/MiniMax-H3 text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors text_encoders
.venv\Scripts\python.exe fetch_model.py Comfy-Org/MiniMax-H3 vae/minimax_h3_video_vae_int8_convrot.safetensors vae
.venv\Scripts\python.exe fetch_model.py Comfy-Org/MiniMax-H3 vae/minimax_h3_audio_vae_fp32.safetensors vae
```

H3 的权重要占约 40GB 内存；文本编码器是 nvfp4 格式，40 系显卡没有 FP4，ComfyUI 模拟着算（实测文本编码约 25 秒）。描述里可以写对白、音效和音乐。

H3 的实测（2026-12-20，同一张图、种子 42、512×736、124 帧）：

- 8 步版 5 秒的视频 114 秒（模型已加载时），其中采样 72 秒；换模型后的第一段多花约 50 秒。和 Wan2.2 官方 4 步版差不多快，但它是每秒 24 帧、带声音。
- 动作跟得准：把手从口袋里拿出来挥手，还说了一声 “Hi!”；另外两张图里的“转头挥手”“打开礼盒”也都做到了。人脸和背景保持得好。
- 颜色从第一帧起就比原图稍浓（饱和度 34，原图 28），但 5 秒内一直稳定，不像 Mega 那样越来越艳。
- 20 步版 240 秒（含重新加载模型），画面和 8 步版几乎一样，平时用 8 步版就够。

![同一张图、同一个种子：上面一行 Mega，下面一行官方 4 步版](examples/i2v/mega_vs_wan22.jpg)

*同一张图、同一个种子（42），描述 “The young man smiles warmly, raises his right hand and waves at the camera.”。上面一行是 Mega：挥手幅度大，但镜头自己推近了，画面越来越亮、越来越艳，背景也变了。下面一行是官方 4 步版：只动了该动的手和表情，其余和原图一致。视频见 [`examples/i2v/person_wave_wan22.mp4`](examples/i2v/person_wave_wan22.mp4)。*

**怎么选**（2026-12-19 实测：同一张图、种子 42、512×752、81 帧，三种动作各一段）：

| 动作 | Mega v12 | 官方 4 步 |
|---|---|---|
| 走向镜头 | 走了，镜头跟着后退；背景变成一条更亮的砖墙巷子，脸有些变样 | 走了；背景、暗调和脸都和原图一致 |
| 微笑挥手 | 挥了，幅度大；镜头自己推近到半身 | 微笑、抬右手挥手；镜头不动 |
| 镜头环绕 | 镜头动了：到第 5 秒人已经是侧面，背景的透视也跟着变（巷子被重画了） | 没做到：几乎是静止画面，最后人往前迈了一步 |
| 用时（模型已加载） | 212–215 秒 | 97–100 秒 |

- **官方 4 步版最忠实于原图，也最快。** 人脸、衣服、背景和色调从头到尾基本不变。弱点是镜头运动：“镜头环绕”它没做出来，要环绕、推拉这类效果时 Mega 更听话。
- **Mega 动作和镜头更大胆，“镜头环绕”只有它做出来了，但会跑偏。** 三段视频都是从第 1 秒起越来越亮、越来越艳：原图的平均饱和度是 27.7（0–255），Mega 第 0 帧就到了 35，第 5 秒涨到 51–62；官方版一直在 26–28。背景会被重画成别的样子，人脸到后面也像换了个人。
- **第 0 帧和原图的接近程度（PSNR，越高越接近）：** Mega 34.0–34.3 dB，官方 4 步版 37.8–37.9 dB，官方原版 20 步 36.2–36.3 dB。
- **官方原版 20 步没有明显更好。** 跑了“走向镜头”和“镜头环绕”两段，每段 12 分 40 秒，是 4 步版的 7 倍多。画面和 4 步版一样忠实于原图，略软一些；“镜头环绕”里人站着没动，镜头只横移了一点。平时用 4 步版就够了。
- **两个模型都没做到的：** “把手从口袋里拿出来”，三个设置都让手一直插在口袋里。
- **同步播放的对比页：** 用浏览器打开 [`html/i2v-compare.html`](html/i2v-compare.html)，可以并排、滑动、来回切换着看这几段视频。

**先下载模型：**

```bat
rem 官方 I2V（约 29GB）：高噪、低噪两个模型和两个 4 步加速 LoRA
.venv\Scripts\python.exe fetch_model.py Comfy-Org/Wan_2.2_ComfyUI_Repackaged split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors diffusion_models
.venv\Scripts\python.exe fetch_model.py Comfy-Org/Wan_2.2_ComfyUI_Repackaged split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors diffusion_models
.venv\Scripts\python.exe fetch_model.py Comfy-Org/Wan_2.2_ComfyUI_Repackaged split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors loras
.venv\Scripts\python.exe fetch_model.py Comfy-Org/Wan_2.2_ComfyUI_Repackaged split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors loras
rem 官方 I2V 还要 umt5 文本编码器（6.3GB）和 Wan VAE（0.24GB），和视频换装共用，下载过就不用再下
.venv\Scripts\python.exe fetch_model.py Comfy-Org/Wan_2.1_ComfyUI_repackaged split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors text_encoders
.venv\Scripts\python.exe fetch_model.py Comfy-Org/Wan_2.2_ComfyUI_Repackaged split_files/vae/wan_2.1_vae.safetensors vae
rem Mega（23GB），和视频换装共用
.venv\Scripts\python.exe fetch_model.py Phr00t/WAN2.2-14B-Rapid-AllInOne Mega-v12/wan2.2-rapid-mega-aio-v12.safetensors checkpoints
```

两个模型不用都下：只下其中一个，页面上另一个会显示成“缺模型文件”并给出下载命令，下载完刷新页面就能选。

**网页版：** 打开 http://127.0.0.1:7860/i2v/ ，或者点页面顶部的“图生视频”。

1. 上传一张图。人物、风景都可以，视频的画面比例跟着图片走。
2. 选模型。默认是官方 4 步版；想要更大的动作或镜头运动可以试 Mega。
3. 写动作描述，或者点下面的示例。一次只写一个主要动作。
4. 选视频长度（1–5 秒），点 **生成视频**。
5. 完成后可以播放、下载视频。下面还有一张抽帧预览图：原图加上从视频里均匀抽的 6 帧。

- **高级设置：** 随机种子、分辨率（Mega 可以选 720p，很慢）、采样步数（默认跟着模型走）。
- **结果位置：** `outputs\i2v_demo\<任务 id>\`，里面有上传的图片、`result.mp4` 和 `frames.jpg`。
- **显卡和内存：** 和其他页面共用一块显卡。
  - 同一个模型连着生成，不用重新加载。
  - 上一个任务用的不是同一套模型时（别的页面的任务，或者在这一页换了模型），会先让 ComfyUI 卸掉所有模型、清空缓存，再加载要用的。
  - 这样内存里不会同时留着两套大模型：Mega 23GB，官方版两个模型各 13GB 再加 6GB 的文本编码器，合起来约 56GB，64GB 的内存会很紧张。

**命令行版：**

```bat
.venv\Scripts\python.exe i2v.py examples\clothes_swap\person.png --prompt "The young man smiles warmly, raises his right hand and waves at the camera." --seed 42
.venv\Scripts\python.exe i2v.py examples\clothes_swap\person.png --prompt "The young man walks slowly toward the camera." --model mega --seed 42
```

- **ComfyUI：** 没在运行时会自动在后台启动，跑完自动关闭。如果已经开着（网页 Demo 或 `run_comfyui.bat`），就直接用开着的那个。
- **结果：** 保存在 `outputs\i2v\`，视频叫 `<图片名>_<模型>_<描述开头几个词>_<种子>.mp4`，旁边还有一张抽帧预览图 `..._frames.jpg`。

| 参数 | 默认 | 说明 |
|---|---|---|
| `--prompt` | — | 英文描述，写清楚谁、做什么动作、镜头怎么动 |
| `--model` | wan22 | `wan22`（官方 + 4 步 LoRA）、`mega`（社区合并版）、`wan22-full`（官方原版 20 步，很慢） |
| `--seconds` | 5 | 视频长度，1–5 秒 |
| `--size` | 480p | 画面面积约等于 832×480，宽高按原图比例取 16 的倍数。`720p` 只有 Mega 能选，慢很多 |
| `--seed` | 随机 | 固定之后结果可以复现 |
| `--steps` | 跟着模型 | 采样步数：`wan22` 和 `mega` 是 4，`wan22-full` 是 20。官方版的两个模型各跑一半 |
| `--sampler`、`--scheduler` | 跟着模型 | `wan22`：euler、simple（官方模板）；`mega`：dpmpp_sde、beta（作者对 v12 推荐的设置） |
| `--shift` | 跟着模型 | 采样偏移：`wan22` 是 5，`mega` 是 8 |
| `--negative` | 跟着模型 | 反向描述。cfg 为 1 时不起作用，只有 `wan22-full`（cfg 3.5）用得上，默认是官方模板里那句 |
| `--export-workflow 路径` | — | 另存一份 `路径_api.json`（API 格式工作流） |

**原理：**

官方 I2V（`wan22`、`wan22-full`）：
- Wan2.2 的 14B 模型拆成了两个：**高噪模型**负责去噪的前半段，这时画面还全是噪声，它决定构图和动作；**低噪模型**负责后半段，补细节。
- 工作流里是两个 `KSamplerAdvanced` 接力。4 步时，第一个用高噪模型从第 0 步跑到第 2 步，把还带着噪声的结果交给第二个；第二个用低噪模型从第 2 步跑到结束。
- 起始帧交给 `WanImageToVideo`：图片和后面 80 帧灰色画面一起编码，拼进模型的输入里，再用一个蒙版标出“第 0 帧是给定的”。
- 4 步靠的是 lightx2v 的加速 LoRA，高噪、低噪各一个，cfg 1。不加 LoRA 就是官方原版：20 步、cfg 3.5，每步要算两次。
- 16GB 显存放不下两个 13GB 的模型，ComfyUI 会轮流把它们搬进显存，所以每段视频里有两次约 10 秒的“换模型”。

Mega（`mega`）：
- Mega 里带了 VACE，图生视频就是靠它实现的。
- 给 `WanVaceToVideo` 的控制视频只有 1 帧，就是原图；蒙版也只有 1 帧，值为 0，表示“保持不变”。
- 不够 81 帧的部分，这个节点会自己补上：画面补灰色，蒙版补 1，表示“由模型生成”。
- 所以第 0 帧就是原图，后面 80 帧由模型接着往下画。
- 作者自带的工作流用插件 KJNodes 的 `WanVideoVACEStartToEndFrame` 做同一件事，这里换成了自带节点。

**说明：**
- **速度（RTX 4090 Laptop，512×752，5 秒视频）：**
  - **官方 4 步版：** 模型已加载时 97–100 秒。换模型后的第一段要从硬盘读两个 13GB 的模型，多花 0.5–1.5 分钟（实测 127 秒那次，文件刚下载完、还在系统缓存里）。两个模型各跑 2 步，每个阶段约 33 秒（其中约 10 秒是把模型搬进显存），其余是文本编码、图片编码和视频解码。
  - **Mega：** 模型已加载时 212–215 秒，第一次含加载约 250 秒。`dpmpp_sde` 每步要算两次。1 秒的视频也要 1 分半，因为文本编码器每次都要重新跑，图片要编码，视频要解码。
  - **官方原版 20 步：** 759–761 秒（约 12 分 40 秒，含加载）。cfg 3.5 时每步要算两次，每步约 36 秒，一共 20 步。
  - **ComfyUI 没开时：** 启动还要再加约 40 秒。
- **内容限制：** 图生视频动的是照片里的人。描述里要求裸露、脱衣、透视、内衣、带性暗示，或者涉及未成年人的，会被拒绝，规则和视频换装相同。
- **许可：** 官方模型（Wan-AI/Wan2.2-I2V-A14B）和 lightx2v 的加速 LoRA 都是 Apache-2.0。Mega 的仓库写的也是 Apache-2.0，但它混合了好几个社区模型和加速 LoRA，作者已经停止维护。

## 图生视频 Demo（官方模型）

一张图加一句描述，生成最长 5 秒的视频。四个模型放在同一页，点按钮切换：

| 选项 | 是什么 | 声音 | 5 秒视频的用时（模型已加载） |
|---|---|---|---|
| **LTX-2.5**（默认） | Lightricks 官方，22B 蒸馏版 | 有 | 720p 78 秒，480p 54 秒 |
| **MiniMax H3 · 8 步**、**20 步** | MiniMax 官方 | 有 | 约 2 分钟、约 3 分钟 |
| **Wan2.2 官方 · 4 步**、**20 步** | 阿里官方，高噪、低噪两个模型接力 | 没有 | 约 1 分 40 秒、约 13 分钟 |
| **Wan2.2 Rapid Mega v12** | 社区合并版，一个文件 | 没有 | 约 3 分半 |

- **怎么选：** 要快、要画面大用 LTX-2.5；要动作准用 H3；要最忠实于原图用 Wan2.2 官方 4 步；要大幅度的镜头运动用 Mega。
- **用法：** 打开 http://127.0.0.1:7860/video/ ，上传图片、选模型、写描述，点 **生成视频**。跑的时候刷新页面，会接着显示进度。
- **下载：** 只下要用的模型就行，页面上缺哪个会显示哪个的下载命令。H3、Wan2.2 官方和 Mega 的命令见上一节。LTX-2.5 共约 40GB，在 Hugging Face 上要登录申请，`fetch_model.py` 会自动改从 ModelScope 上 Lightricks 的官方公开仓库下，不用登录：

```bat
.venv\Scripts\python.exe fetch_model.py Lightricks/LTX-2.5 diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors diffusion_models
.venv\Scripts\python.exe fetch_model.py Lightricks/LTX-2.5 text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors text_encoders
.venv\Scripts\python.exe fetch_model.py Lightricks/LTX-2.5 vae/ltx-2.5-video-vae-bf16.safetensors vae
.venv\Scripts\python.exe fetch_model.py Lightricks/LTX-2.5 vae/ltx-2.5-audio-vae-bf16.safetensors vae
.venv\Scripts\python.exe fetch_model.py Lightricks/LTX-2.5 latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors latent_upscale_models
```

**去掉或增加模型：** 代码都在 `demos\video.py` 里，一个模型一段，模型文件、生成设置、工作流和页面上的文字都在它自己那一段。

| 要做什么 | 怎么改 |
|---|---|
| 去掉一个模型 | 把它那一段从 `▼▼▼` 到 `▲▲▲` 全部注释掉，页面上的按钮、说明和下载提示会一起消失 |
| 只去掉一个选项（比如 H3 只留 8 步版） | 只注释掉对应的那一个 `add_model(...)` |
| 换默认模型 | 把那一段挪到最前面 |
| 加一个模型 | 照着现有的一段抄，字段的意思见 `add_model()` 的说明 |
| 去掉整个标签页 | 在 `demo.py` 的 `DEMOS` 里注释掉那一行 |

改完双击 `clean_cache.bat` 重启才生效。

- **LTX-2.5 和 H3 的对比（2026-12-26，同一张图、同一句描述、种子 42）：** LTX-2.5 快一倍（480p 54 秒对 114 秒），人物、衣服和背景都保持得好。但人会自己往镜头走，描述里并没有要求；H3 站在原地挥手，更听话。颜色两边都比原图稍浓，LTX 越往后越浓一点。
- **内存和显存：** 跑 LTX-2.5 时显存基本用满，64GB 内存最低剩 5.6GB，最好先关掉别的大程序。换到另一个模型时会先卸掉上一个；只差加速 LoRA 的两个选项（8 步和 20 步、4 步和 20 步）之间切换不用重新加载主模型。
- **LTX-2.5 没有接提示词扩写。** 官方模板默认用另一个小模型 `gemma4_e2b` 把描述自动写长。直接用官方模板时要把它也下了（5.2GB）：缺了它，关掉扩写开关也会报错，因为 ComfyUI 提交前会检查所有连着的节点。
- **结果位置：** `outputs\video_demo\<任务 id>\`，里面有上传的图片、`result.mp4` 和抽帧预览图 `frames.jpg`。
- **内容限制：** 要求裸露、脱衣、透视、内衣、带性暗示，或者涉及未成年人的描述会被拒绝。
- **许可：** LTX-2.5 是 LTX-2.x Community License，H3 是 MiniMax H3 Community License，商用前请先看条款。Wan2.2 官方是 Apache-2.0。

## 命令行怎么用

```bat
rem 换上衣
.venv\Scripts\python.exe clothes_swap.py 照片.jpg --target t-shirt --prompt "a red and black plaid flannel shirt"

rem 批量处理整个文件夹
.venv\Scripts\python.exe clothes_swap.py 照片目录 --target jacket --prompt "a beige trench coat" --out 结果目录

rem 一次换上衣和裤子
.venv\Scripts\python.exe clothes_swap.py 照片.jpg --target "t-shirt, jeans" --prompt "a white linen button-up shirt and black tailored trousers"

rem 只看识别出的蒙版（几秒钟），用来调 --target 和 --threshold
.venv\Scripts\python.exe clothes_swap.py 照片.jpg --target jeans --mask-only

rem 生成一张虚构人物的测试图
.venv\Scripts\python.exe clothes_swap.py --make-sample person.png
```

| 参数 | 默认值 | 作用 |
|---|---|---|
| `--target` | clothes | 要换掉的衣物（英文）。越具体越准：t-shirt、shirt、jacket、dress、jeans、skirt；`clothes` 往往只选中上衣。多个用逗号分隔，比如 `t-shirt, jeans`（一次换几件） |
| `--prompt` | — | 新衣服的描述（英文） |
| `--out` | `outputs\clothes_swap` | 结果保存目录 |
| `--grow` | 16 | 蒙版向外扩的像素数。新衣服比原来宽大时调大 |
| `--feather` | 24 | 羽化半径（1–31），越大边缘过渡越柔和 |
| `--threshold` | 0.5 | SAM3 识别阈值，识别不到时调低 |
| `--refine-denoise` | 0.35 | 细节修复强度，设成 0 表示跳过 |
| `--seed` | 随机 | 固定之后结果可以复现 |
| `--steps` | 20 | 采样步数 |
| `--fp8` | 关 | 以 fp8 加载 FLUX Fill，内存和显存占用约减半，画质略降（未实测） |
| `--export-workflow 路径` | — | 导出 `路径.json`（ComfyUI 网页格式）和 `路径_api.json`（API 格式） |

每张图输出三个文件：

- `*_result.png`：结果，原分辨率
- `*_compare.png`：原图 | 蒙版 | 结果
- `*_mask.png`：羽化后的蒙版

脚本的行为：

- ComfyUI 没开时会自动在后台启动，跑完自动关闭。批量处理时，先双击 `run_comfyui.bat` 让 ComfyUI 一直开着，模型就不用每次重新加载。
- 每张图先只跑识别，没找到衣物就跳过，不会白跑一遍重绘。

<details>
<summary>示例图是用这些命令生成的</summary>

```bat
.venv\Scripts\python.exe clothes_swap.py --make-sample examples\clothes_swap\person.png --seed 7
.venv\Scripts\python.exe clothes_swap.py examples\clothes_swap\person.png --out examples\clothes_swap --target t-shirt --prompt "a short-sleeve red and black buffalo plaid flannel shirt" --seed 101
.venv\Scripts\python.exe clothes_swap.py examples\clothes_swap\person.png --out examples\clothes_swap --target t-shirt --prompt "a short-sleeve hawaiian shirt with a bold tropical floral print, teal and orange" --seed 202
.venv\Scripts\python.exe clothes_swap.py examples\clothes_swap\person.png --out examples\clothes_swap --target jeans --prompt "slim beige chino trousers" --seed 303
.venv\Scripts\python.exe clothes_swap.py --make-sample examples\clothes_swap\woman.png --seed 8 --prompt "full body photo of a young woman in her twenties standing on a quiet city sidewalk, wearing a plain white t-shirt, a black knee-length skirt and white sneakers, natural daylight, realistic photo, 35mm"
.venv\Scripts\python.exe clothes_swap.py examples\clothes_swap\woman.png --out examples\clothes_swap --target t-shirt --prompt "a short-sleeve pastel pink silk blouse" --seed 404
.venv\Scripts\python.exe clothes_swap.py examples\clothes_swap\woman.png --out examples\clothes_swap --target skirt --prompt "a knee-length red and green tartan pleated skirt" --seed 505
.venv\Scripts\python.exe clothes_swap.py examples\clothes_swap\woman_t-shirt_a-short-sleeve-pastel_result.png --out examples\clothes_swap --target skirt --prompt "a knee-length beige linen a-line skirt" --seed 606
```

</details>

## 原理

| 步骤 | 节点 | 作用 |
|---|---|---|
| ① 输入 | LoadImage → ImageScaleToTotalPixels | 缩放到约 1MP 的工作分辨率 |
| ② 识别衣物 | SAM3_Detect（文字提示） | 按英文词找到衣物，输出蒙版。多个目标分别识别，再用 MaskComposite 合并 |
| ③ 蒙版羽化 | GrowMask → ImageBlur | 先向外扩，给新衣服留余量；再做高斯模糊，让边缘从 0 到 1 渐变 |
| ④ 局部重绘 | FLUX.1 Fill：InpaintModelConditioning + DifferentialDiffusion | 模型能看到周围的身体、光线和背景，在蒙版里按描述画出新衣服。蒙版的灰度决定每个像素改多少，所以新旧之间没有硬边 |
| ⑤ 细节修复 | KSampler（denoise 0.35）→ VAEDecodeTiled → ImageCompositeMasked | 在潜空间里低强度再重绘一遍，修接缝、补纹理；分块解码，避免显存不够时卡住；最后按蒙版贴回原图：原分辨率，蒙版外的像素和原图完全一样 |

想在 ComfyUI 里看完整的节点图，有两种方法：

- 双击 `run_comfyui.bat`，打开 http://127.0.0.1:8188 ，把 `workflows\clothes_swap.json` 拖进去。节点按步骤分好了组。
- 把任意一张结果 PNG 拖进去：图片里带着生成它的工作流。

## 效果和局限

2026-12-12 的实测结果，用的还是上面那两位虚构人物：

- **同类替换效果很好。** 短袖换短袖、裤子换裤子、裙子换裙子，版型、褶皱、光影都很自然，见上文“效果”。
- **可以一次换几件。** `--target "t-shirt, jeans"` 会把两块蒙版合起来，用一句描述同时换掉上衣和裤子：

  ![T 恤 + 牛仔裤 → 白色亚麻衬衫 + 黑色西裤：原图 | 蒙版 | 结果](examples/capability/shirt_and_trousers_compare.png)

- **衣服上的文字也能画。** `a black t-shirt with the word COMFY printed in large bold white letters`，字母清楚端正：

  ![T 恤印字：原图 | 蒙版 | 结果](examples/capability/text_print_compare.png)

- **衣服“变长”做不到。** 新衣服只能画在识别出的衣服范围里：

  | T 恤 → 长袖衬衫：画成了挽到上臂的短袖 | 半身裙 + 腿 → 及踝长裙：还是一条短裙 |
  |---|---|
  | ![](examples/capability/long_sleeve_tshirt_only_compare.png) | ![](examples/capability/maxi_skirt_skirt_leg_compare.png) |

  试过把身体部位也加进蒙版，都不行：
  - `arm`、`arms`、`human arm`、`forearm`：SAM3 都识别不出插在口袋里的手臂。
  - `leg`：只识别出一条腿，模型为了和另一条光腿保持一致，还是画了短裙。
  - `skin`：会把脸也算进去。

  换装流水线要实现“变长”，得换一种方法生成身体部位的蒙版（比如用人体姿态估计），目前还没做。指令编辑 Demo 不用蒙版，已经能做到，见上文“指令编辑 Demo”。
- **边缘可能有残影。** 新衣服比旧衣服窄时，羽化过渡区里会隐约看到旧衣服的轮廓，比如上面几张图的左肩。可以试试调大 `--grow`，让旧衣服完全落在蒙版内部。
- **`--target` 要具体。** `clothes` 往往只选中上衣，写 `t-shirt`、`jeans` 这类具体名称更准。拿不准时先用 `--mask-only` 看一眼蒙版。
- **描述用英文。** SAM3 和 FLUX 的文本编码器都是用英文训练的。
- **有内容限制。** 描述里要求裸露、脱衣、透视或内衣的请求会被拒绝，命令行和网页都一样；其他服装都可以，包括泳装。

## 速度和硬件

在 RTX 4090 Laptop（16GB）+ 64GB 内存上的实测：

- 模型已经在内存里时，每张图约 1.5 分钟（实测 86 秒）：两轮各 20 步采样，每步约 1.3–1.5 秒。
- ComfyUI 刚启动后的第一张图，要先把约 32GB 模型读进内存，实测 4–13 分钟。
- **瓶颈是内存。** 后台开着 Blender、Unity 这类程序时，物理内存被占满，系统只好用硬盘上的页面文件，单张图会慢到 4–9 分钟。跑之前尽量关掉它们，或者试试 `--fp8`。
- **显存溢出时看起来像卡住。** 显存不够时，Windows 会把放不下的部分挪到内存里，而不是报错，程序看起来就像卡住了。流水线已经用分块解码避开了最容易出问题的那一步。
- **想让显存不够时直接报错**，可以在 NVIDIA 控制面板 → 管理 3D 设置里，把 `CUDA - Sysmem Fallback Policy` 设为 `Prefer No Sysmem Fallback`。

## 仓库里还有什么

| 路径 | 说明 |
|---|---|
| `app/` | 独立的换装程序，重画用的模型可以换（FLUX.1 Fill dev、OneReward、FLUX 3 Image Klein）。自带网页、命令行、模型清单和下载脚本，只用 Python 标准库，不引用这个目录以外的代码。说明见 [`app/README.md`](app/README.md) |
| `clothes_swap.py` | 换装流水线：命令行入口 + 换装 Demo 共用的处理流程 |
| `demo.py`、`run_demo.bat` | 网页 Demo 的入口：几个 Demo 在同一个地址，页面顶部切换（后端用 aiohttp，ComfyUI 已经依赖它，不用另外安装） |
| `demos/` | 各个 Demo 的代码：`edit.py` 指令编辑、`fill.py` 局部重绘、`swap.py` 换装、`vswap.py` 视频换装、`i2v.py` 图生视频、`video.py` 图生视频（官方模型，一个模型一段）、`t2i.py` 文生图，`common.py` 是共用的任务队列、接口和内容检查；页面在 `demos/web/` |
| `demos/template.py`、`demos/web/template.html` | 新建 Demo 的模板：照片 → ComfyUI 工作流 → 结果，不用模型就能跑（用的是自带的模糊节点）。复制改名后照着 `template.py` 开头的步骤改，再在 `demo.py` 里注册 |
| `docs/new-demo.md` | 如何新建一个网页 Demo：整体结构、可以直接用的函数、从模板开始的每一步、调试方法和常见问题 |
| `docs/add-model.md` | 如何给 `app/` 加新模型：只改 `models.json` 的情况、要改一个函数的情况、加一种新架构的六处改动，带实测过的例子 |
| `docs/switch-model.md` | 如何给视频换装、图生视频换模型：改哪个文件、`MODELS` 每个字段的意思、换默认和加新模型的步骤、例子、验证方法和常见问题 |
| `flux_demo.py` | 文生图的命令行版，和文生图 Demo 共用同一套节点 |
| `i2v.py` | 图生视频（命令行）：一张图加一句描述，生成 5 秒视频（Wan2.2 官方 I2V、Rapid Mega v12 或 MiniMax H3，只用 ComfyUI 自带节点） |
| `transition/` | 换装前后的过渡效果，不用 ComfyUI 和显卡：`video_transition.py` 把换装前、换装后两段视频合成一段逐渐变过去的视频，`image_transition.py` 把两张图片做成过渡的小视频或动图（mp4 / webp / gif）；过渡方式有淡化、四个方向的扫过和从中心扩开，`blend.py` 是两个脚本共用的部分。用法见各脚本开头 |
| `workflows/` | 换装工作流：`clothes_swap.json` 是网页格式，`clothes_swap_api.json` 是 API 格式 |
| `examples/clothes_swap/` | 示例：虚构人物原图、蒙版、结果和对比图 |
| `examples/capability/` | 能力测试的对比图：一次换几件、印文字、长袖、长裙 |
| `examples/flux3_klein/` | 指令编辑（FLUX 3 Image Klein）的对比图：格子衬衫、长袖、长裙 |
| `examples/i2v/` | 图生视频的示例：结果视频、抽帧预览图、API 格式工作流，以及两个模型的对比图 |
| `run_comfyui.bat` | 启动 ComfyUI 网页界面（http://127.0.0.1:8188 ），带插件管理器 |
| `stop_comfyui.bat`、`stop_comfyui.py` | 关掉本项目在运行的 ComfyUI 和网页 Demo，包括后台没有窗口的。加 `--list` 只列出不关闭 |
| `clean_cache.bat`、`clean_cache.py` | 清理缓存并重启：关服务、删临时文件，可选删生成的图片和上传的照片，再重新打开刚才开着的服务。加 `--list` 只看不动手，`--outputs` 不询问直接删图片，`--no-restart` 清理完不重新打开 |
| `api_demo.py` | 通过 API 调用 ComfyUI 出图的最小示例（SD1.5 文生图） |
| `fetch_model.py` | 模型下载工具：找最快的源，并校验官方 sha256 |
| `ComfyUI/` | ComfyUI 官方源码（git 子模块）。模型在 `ComfyUI/models/`，结果在 `ComfyUI/output/` |

`api_demo.py` 用到 SD1.5 模型，运行前先下载：

```bat
.venv\Scripts\python.exe fetch_model.py Comfy-Org/stable-diffusion-1.5 v1-5-pruned-emaonly-fp16.safetensors checkpoints
.venv\Scripts\python.exe api_demo.py "a lighthouse at dusk, oil painting" --seed 42
```

## 更新 ComfyUI

```bat
git submodule update --remote ComfyUI
uv pip install --python .venv\Scripts\python.exe -r ComfyUI\requirements.txt -r ComfyUI\manager_requirements.txt
git add ComfyUI
git commit -m "Update ComfyUI"
```

直连 GitHub 太慢时，第一条可以改成 `git -c http.proxy=http://127.0.0.1:<代理端口> submodule update --remote ComfyUI`。

## 注意事项

- **许可：** FLUX.1 Fill [dev] 是非商用许可，学习和个人使用没问题，商用要另外取得授权。FLUX 3 Image Klein 用的是 FLUX Kommunity License，下载前要在模型页同意，具体条款以模型页为准。
- **照片授权：** 只处理你有权使用的照片。用别人的照片换装，要先得到对方同意。
- **启动参数：** 不要加 `--lowvram` 之类号称能提速的启动参数，ComfyUI 官方说它们实际上会更慢。
- **模型格式：** 模型优先选 fp8 版本，40 系显卡没有 fp4 硬件加速。官方不建议用 GGUF，推荐 ComfyUI 原生的量化格式。
- **git 代理：** `run_comfyui.bat` 会读取 Windows 系统代理，只让本次 ComfyUI 里安装自定义节点的 git 操作走代理，不改全局 git 配置。
