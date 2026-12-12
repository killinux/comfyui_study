# ComfyUI 学习环境

2026-12-12 手动安装：ComfyUI v0.48.0、PyTorch 2.14.1（CUDA 13.0）、Python 3.13.12，显卡 RTX 4090 Laptop 16GB。

## 目录

| 路径 | 说明 |
|---|---|
| `ComfyUI/` | 官方源码（git 子模块，固定在 v0.48.0）。模型放在 `ComfyUI/models/<类型>/`，生成结果在 `ComfyUI/output/` |
| `.venv/` | 独立的 Python 3.13 环境（由 uv 管理），不影响系统里的其他 Python |
| `run_comfyui.bat` | 双击启动 |
| `api_demo.py` | 通过 API 调用 ComfyUI 出图的最小示例 |
| `fetch_model.py` | 从最快的源下载模型，并用 Hugging Face 官方 sha256 校验 |
| `clothes_swap.py` | 全自动换装流水线（见下文） |
| `workflows/` | 换装工作流：`clothes_swap.json` 可以拖进网页查看，`clothes_swap_api.json` 是 API 格式 |
| `examples/clothes_swap/` | 换装示例：虚构人物原图、蒙版、结果和对比图 |

## 启动

双击 `run_comfyui.bat`，看到 `To see the GUI go to: http://127.0.0.1:8188` 后，用 Chrome 或 Edge 打开这个地址。关掉控制台窗口就退出了。

## 已下载的模型

| 文件 | 目录 | 用途 |
|---|---|---|
| `v1-5-pruned-emaonly-fp16.safetensors` | `checkpoints` | SD1.5，默认工作流用的就是它 |
| `vae-ft-mse-840000-ema-pruned.safetensors` | `vae` | SD1.5 的改进版 VAE，可以用 Load VAE 节点替换模型自带的 VAE |

## 下载更多模型

```bat
.venv\Scripts\python.exe fetch_model.py <HF 仓库> <仓库内文件路径> <models 下的子目录>
```

例：`.venv\Scripts\python.exe fetch_model.py Comfy-Org/stable-diffusion-1.5 v1-5-pruned-emaonly-fp16.safetensors checkpoints`

脚本依次尝试 ModelScope 直连、hf-mirror 直连、Hugging Face（经系统代理），中断后重新运行会接着下载。仓库名和文件路径可以在模板的“缺少模型”提示里找到，也可以去 Hugging Face 的模型页面查。

本机实测速度（2026-12-12）：

| 内容 | 最快来源 | 速度 |
|---|---|---|
| 模型 | ModelScope 直连 | 12–26 MB/s |
| 模型（ModelScope 上没有时） | hf-mirror.com 直连 | 约 7 MB/s |
| PyTorch | download.pytorch.org 直连 | 10–33 MB/s |
| pip 包 | 腾讯云镜像直连 | 约 12 MB/s |
| 作为对比：经系统代理访问 Hugging Face / GitHub | | 约 2.5 MB/s |

## 调用 API

先启动 ComfyUI，然后运行：

```bat
.venv\Scripts\python.exe api_demo.py "a lighthouse at dusk, oil painting" --seed 42
```

## 全自动换装流水线（`clothes_swap.py`）

整个流程只用 ComfyUI 自带的节点，不需要装插件：

| 步骤 | 节点 | 作用 |
|---|---|---|
| ① 输入 | LoadImage → ImageScaleToTotalPixels | 缩放到约 1MP 的工作分辨率 |
| ② 自动识别衣物 | SAM3_Detect（文字提示） | 按英文词（如 `t-shirt`）找到衣物，输出蒙版 |
| ③ 蒙版羽化 | GrowMask → ImageBlur | 蒙版先向外扩展，再高斯模糊，让新旧边缘自然过渡 |
| ④ 局部重绘 | FLUX.1 Fill：InpaintModelConditioning + DifferentialDiffusion | 在蒙版内按描述画出新衣服；软蒙版逐像素控制改动强度 |
| ⑤ 细节修复 | KSampler（denoise 0.35）→ VAEDecodeTiled → ImageCompositeMasked | 在潜空间里接着用 0.35 的强度再重绘一遍，修接缝、补纹理；然后分块解码，按蒙版贴回原图：原分辨率，蒙版外的像素和原图完全一样 |

```bat
rem 换上衣
.venv\Scripts\python.exe clothes_swap.py 照片.jpg --target t-shirt --prompt "a red and black plaid flannel shirt"
rem 批量处理整个文件夹
.venv\Scripts\python.exe clothes_swap.py 照片目录 --target jacket --prompt "a beige trench coat" --out 结果目录
rem 只看识别出的蒙版（几秒钟），用来调 --target 和 --threshold
.venv\Scripts\python.exe clothes_swap.py 照片.jpg --target jeans --mask-only
```

ComfyUI 没开时，脚本会自动在后台启动，跑完自动关闭。脚本会先只跑识别：没找到衣物就跳过这张图，不会白跑一分钟重绘。

每张图输出到 `outputs\clothes_swap\`（可以用 `--out` 改）：

- `*_result.png`：结果，原分辨率
- `*_compare.png`：原图 | 蒙版 | 结果
- `*_mask.png`：羽化后的蒙版

结果 PNG 里带着完整工作流，拖进网页就能看到分好组的节点图。也可以直接把 `workflows\clothes_swap.json` 拖进去。

`examples/clothes_swap/` 里的示例是用下面这些命令生成的。人物都是用 `--make-sample` 生成的虚构人物，最后一条在“换上衣”的结果上再换裙子：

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

| 参数 | 默认值 | 作用 |
|---|---|---|
| `--target` | clothes | 要换的衣物（英文）。越具体越准：t-shirt、shirt、jacket、dress、jeans、skirt。`clothes` 往往只选中上衣 |
| `--prompt` | — | 新衣服的描述（英文） |
| `--grow` | 16 | 蒙版外扩的像素数。新衣服比原来宽大时（比如 T 恤换成外套）调大 |
| `--feather` | 24 | 羽化半径（1–31），越大过渡越柔和 |
| `--threshold` | 0.5 | SAM3 识别阈值，识别不到时调低 |
| `--refine-denoise` | 0.35 | 细节修复强度，设成 0 表示跳过 |
| `--seed` | 随机 | 固定之后结果可以复现 |
| `--fp8` | 关 | 以 fp8 加载 FLUX Fill，内存和显存占用约减半，画质略降（未实测） |

用到的模型共约 36GB，都已下载并校验过：

| 文件 | 目录 | 大小 |
|---|---|---|
| `sam3.1_multiplex_fp16.safetensors` | checkpoints | 1.7GB |
| `flux1-fill-dev.safetensors` | diffusion_models | 23.8GB |
| `t5xxl_fp16.safetensors`、`clip_l.safetensors` | text_encoders | 9.8GB、0.25GB |
| `ae.safetensors` | vae | 0.34GB |

FLUX.1 Fill [dev] 是非商用许可。不要用别人的照片做换装，除非对方同意。

### 速度和显存

在这台 RTX 4090 Laptop（16GB）上的实测：

- 模型已经在内存里时，每张图约 1.5 分钟（实测 86 秒）：两轮各 20 步采样，每步约 1.3–1.5 秒。
- ComfyUI 刚启动后的第一张图，要先把约 32GB 模型（FLUX Fill 23.8GB + T5 9.8GB）读进内存，实测要 8–13 分钟。
- 这台机器的瓶颈是内存。实测时后台同时开着 Blender、Unity 和其他 Python 任务，物理内存只剩不到 1GB，系统只好用硬盘上的页面文件，单张图慢到了 4–7 分钟。跑之前尽量关掉这些程序。
- 也可以加 `--fp8`：FLUX 的权重改用 fp8 存储，内存和显存占用大约减半。这个选项我还没有实测。
- 批量处理时，先双击 `run_comfyui.bat` 让 ComfyUI 一直开着。脚本会直接用它，模型不用每次重新加载。
- 有别的程序占着显卡（Unreal Editor、Blender、游戏）时会明显变慢。
- 显存不够时，Windows 会把放不下的部分挪到内存里，而不是报错，表现为程序像卡住一样。FLUX 采样完后显存几乎被它的权重占满，这时整张做 VAE 解码会卡好几分钟。所以流水线改成了分块解码（VAEDecodeTiled），第二轮重绘也直接在潜空间里做，中间不再解码、编码。
- 想让它在显存不够时直接报错，可以在 NVIDIA 控制面板 → 管理 3D 设置里，把 `CUDA - Sysmem Fallback Policy` 设为 `Prefer No Sysmem Fallback`。这样 ComfyUI 遇到显存不足时会自己释放显存，或者改用分块处理。

## 在新机器上搭建

需要 NVIDIA 显卡（驱动 ≥ 580）、git 和 [uv](https://docs.astral.sh/uv/)。`ComfyUI` 是 git 子模块，固定在 v0.48.0（35415ae）。

```bat
git clone --recursive https://github.com/killinux/comfyui_study.git
cd comfyui_study
uv venv .venv --python 3.13
uv pip install --python .venv\Scripts\python.exe torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
uv pip install --python .venv\Scripts\python.exe -r ComfyUI\requirements.txt -r ComfyUI\manager_requirements.txt
.venv\Scripts\python.exe fetch_model.py Comfy-Org/stable-diffusion-1.5 v1-5-pruned-emaonly-fp16.safetensors checkpoints
```

在国内网络下，安装依赖的第二条命令可以加上 `--index-url https://mirrors.cloud.tencent.com/pypi/simple`。换装还需要另外 5 个模型：直接运行 `clothes_swap.py`，缺哪个它会打印出对应的 `fetch_model.py` 下载命令。

## 更新

```bat
git submodule update --remote ComfyUI
uv pip install --python .venv\Scripts\python.exe -r ComfyUI\requirements.txt -r ComfyUI\manager_requirements.txt --index-url https://mirrors.cloud.tencent.com/pypi/simple
git add ComfyUI
git commit -m "Update ComfyUI"
```

最后两条把子模块的新版本记进本仓库。直连 GitHub 太慢时，第一条可以改成 `git -c http.proxy=http://127.0.0.1:<代理端口> submodule update --remote ComfyUI`。

## 注意

- 不要加 `--lowvram` 之类号称能提速的启动参数，官方 README 说它们实际上会更慢。`run_comfyui.bat` 里的 `--enable-manager` 只是打开插件管理器。
- 模型优先选 fp8 版本。40 系显卡没有 fp4 硬件加速。官方不建议用 GGUF，推荐用 ComfyUI 原生的量化格式。
- 生成前先关掉游戏，它们会占用显存和 GPU。
- 本机的 SSD 处于 Intel VMD/RAID 模式，ComfyUI 测不出磁盘速度（日志里显示 `fast_disk=False`），所以会用内存来放卸载的权重，内存紧张时就会变慢（见上文“速度和显存”）。以后跑超大模型时，可以试试 `run_comfyui.bat --fast-disk`，对比一下速度。
- `run_comfyui.bat` 会读取 Windows 系统代理，只让本次 ComfyUI 里访问 GitHub 的 git 操作（安装自定义节点）走代理，不会修改全局 git 配置。
