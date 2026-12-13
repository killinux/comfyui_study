# comfyui_study：基于 ComfyUI 的全自动 AI 换装

上传一张人物照片，写一句新衣服的描述，自动换装。整个流程是：

1. SAM3 识别衣物
2. 蒙版外扩 + 羽化
3. FLUX.1 Fill 局部重绘
4. 细节修复，贴回原图

全部用 ComfyUI 自带的节点，不需要装插件，在本机运行。提供两种用法：**网页 Demo**（拖进照片、点一下）和**命令行**（可以批量处理）。

网页 Demo 里另外还有三个页面：**指令编辑**（FLUX 3 Image Klein，上传照片、用一句话说怎么改，能把短袖改成长袖、短裙改成长裙）、**局部重绘**（OneReward，自己涂出要改的区域，或者往四周扩图）和**文生图**（FLUX.1）。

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

## 视频换装 Demo（Wan2.1 VACE）

上传一段人物视频，选要换的衣物、写新衣服的描述，视频里的这件衣服就换掉了，人、动作、背景和声音保持原样。思路和图片换装一样（先识别衣服，再只重画衣服的区域），每一步换成了视频版：

1. **截取：** 从指定的秒数起截最多 5 秒，转成每秒 16 帧（Wan 训练用的帧率）、约 480p，原视频的声音一起截下来。
2. **识别：** SAM3 按文字在每一帧里找到并跟踪这件衣服（`SAM3_VideoTrack`），得到逐帧的蒙版。
3. **生成：** Wan2.1 VACE 按描述重画蒙版里的区域。它是视频模型，一次看到全部 81 帧，新衣服会跟着人动，前后帧一致。
4. **贴回：** 按羽化后的蒙版贴回原视频，衣服以外的像素不变，再配上原来的声音。

**先下载模型。** 文本编码器和 VAE 两个大小共用；SAM3 跟换装流水线共用，下过就不用再下。两个大小下一个就能用，页面上缺文件的那个会显示下载命令，下完刷新页面就行：

```bat
rem 共用：文本编码器（6.7GB）和 VAE（0.25GB）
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
2. 选模型、要换掉的衣物（英文，和换装 Demo 一样）、新衣服的描述（中英文都可以，也可以点示例）。
3. 建议先点 **只看识别结果**（约 40 秒）：灰色部分就是要重画的区域，看它是不是正好盖住衣服。满意了再点 **开始换装**。
4. 完成后可以切换四个视图：结果、左右对比、识别结果、截取的原视频；结果和对比视频都能下载。

- **速度（RTX 4090 Laptop，5 秒 480p 视频）：** 只看识别约 40 秒；14B 约 4.5 分钟（含第一次加载模型，采样每步约 33 秒）；1.3B 约 2.5 分钟。14B 的衣服质感明显更真实。各个页面共用一块显卡，视频任务跑的时候，其他页面的任务要排队。
- **描述写清楚：** 比如只写 “plaid flannel shirt”，14B 可能画成敞开的格子衬衫套在白 T 恤外面；想要整件就写 “buttoned-up …”。
- **高级设置：** 随机种子、分辨率（14B 可选 720p，慢很多）、采样步数、识别阈值、蒙版外扩。
- **规格：** 结果是每秒 16 帧、约 480p（宽高按原视频比例，取 16 的倍数），不是原视频的规格。
- **局限：**
  - 和图片换装一样，新衣服只能画在识别出的范围里，短袖换长袖这类“变长”的改动做不到。
  - 一次最多 5 秒（VACE 一次生成 81 帧）。更长的视频要分段处理，目前没有做。
  - 衣服被手、包长时间挡住，或者人转身、走出画面时，有的帧可能识别不到；页面会显示在多少帧里找到了衣服，没找到的帧里衣服不会被换。
- **显存：** 识别完以后程序会让 ComfyUI 先把模型移出显存（主要是 SAM3），再开始生成。实测不这样做，VACE 采样会把 16GB 显存挤满，Windows 把放不下的部分挪到内存里，速度掉到几十分之一，看起来就像卡死。
- **结果位置：** `outputs\vswap_demo\<任务 id>\`，里面有上传的视频、`clip.mp4`（截取并转换后的原视频）、`control.mp4`（识别结果）、`mask.mp4`（黑白蒙版）、`result.mp4` 和 `compare.mp4`。
- **有内容限制：** 要求裸露、脱衣、透视、内衣、带性暗示或涉及未成年人的请求会被拒绝；描述成皮肤、“什么都不穿”也一样。
- **工作流：** 节点和参数取自 ComfyUI 自带的模板“Wan2.1 VACE 局部重绘”（`video_wan_vace_inpainting`），代码在 `demos\vswap.py`。和模板的区别：用 SAM3 视频跟踪代替逐帧识别，蒙版区涂灰色（和 VACE 原始实现一致，模板涂的是黑色），结果按蒙版贴回原视频。
- **许可：** Wan2.1 VACE 是 Apache-2.0。加速 LoRA 来自社区仓库 Kijai/WanVideo_comfy，仓库没有写许可。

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
| `demos/` | 各个 Demo 的代码：`edit.py` 指令编辑、`fill.py` 局部重绘、`swap.py` 换装、`vswap.py` 视频换装、`t2i.py` 文生图，`common.py` 是共用的任务队列、接口和内容检查；页面在 `demos/web/` |
| `demos/template.py`、`demos/web/template.html` | 新建 Demo 的模板：照片 → ComfyUI 工作流 → 结果，不用模型就能跑（用的是自带的模糊节点）。复制改名后照着 `template.py` 开头的步骤改，再在 `demo.py` 里注册 |
| `docs/new-demo.md` | 如何新建一个网页 Demo：整体结构、可以直接用的函数、从模板开始的每一步、调试方法和常见问题 |
| `docs/add-model.md` | 如何给 `app/` 加新模型：只改 `models.json` 的情况、要改一个函数的情况、加一种新架构的六处改动，带实测过的例子 |
| `flux_demo.py` | 文生图的命令行版，和文生图 Demo 共用同一套节点 |
| `workflows/` | 换装工作流：`clothes_swap.json` 是网页格式，`clothes_swap_api.json` 是 API 格式 |
| `examples/clothes_swap/` | 示例：虚构人物原图、蒙版、结果和对比图 |
| `examples/capability/` | 能力测试的对比图：一次换几件、印文字、长袖、长裙 |
| `examples/flux3_klein/` | 指令编辑（FLUX 3 Image Klein）的对比图：格子衬衫、长袖、长裙 |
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
