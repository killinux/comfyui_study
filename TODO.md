# TODO

## 实验 FLUX 3 Image Klein（指令编辑）做换装

状态：还没开始，模型也还没下载。下面的信息是 2026-12-12 查的，都还没有实测。

**为什么要试。** 现在的流水线只能在蒙版里重画，所以衣服变不长（短袖改长袖、短裙改长裙都不行）。FLUX 3 Image Klein 是指令编辑模型：给一张图加一句话就能改，不靠蒙版圈定范围，还能再给一张衣服的参考图。它的模型本体只有 5.8GB，能整个放进 16GB 显存；现在的 FLUX.1 Fill 是 23.8GB，放不进去。

### 1. 下载（共约 11GB）

| 文件 | 大小 | 放到 |
|---|---|---|
| `diffusion_models/flux3-image-klein-int8-convrot.safetensors` | 5.83GB | `ComfyUI\models\diffusion_models\` |
| `text_encoders/qwen3vl_4b_int8_convrot.safetensors` | 4.86GB | `ComfyUI\models\text_encoders\` |
| `vae/flux2-vae.safetensors` | 0.34GB | `ComfyUI\models\vae\` |

下载页有两处，内容相同，都要先登录并同意许可协议（FLUX Kommunity License）：

- ModelScope，直连：https://www.modelscope.cn/models/black-forest-labs/flux-3-image-klein-comfy 。ModelScope 之前测过在本机最快，但这个仓库登录后的下载还没验证过。
- Hugging Face 官方，要走代理：https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy

因为要登录，`fetch_model.py` 匿名下不了，只能在浏览器里下。下完用它校验，文件已经在的话只校验、不下载：

```bat
.venv\Scripts\python.exe fetch_model.py black-forest-labs/flux-3-image-klein-comfy diffusion_models/flux3-image-klein-int8-convrot.safetensors diffusion_models
.venv\Scripts\python.exe fetch_model.py black-forest-labs/flux-3-image-klein-comfy text_encoders/qwen3vl_4b_int8_convrot.safetensors text_encoders
.venv\Scripts\python.exe fetch_model.py black-forest-labs/flux-3-image-klein-comfy vae/flux2-vae.safetensors vae
```

仓库里的其他文件第一次实验都不需要：

- `*-bf16`：要 24GB 以上显存。
- `*-nvfp4`：40 系显卡没有 FP4 硬件加速。
- `*-base-*`：未蒸馏的版本，要 50 步、cfg 3.5，慢好几倍。想比质量时再下。
- `qwen3.5_9b_flux3_prompt_upsampler_*`：可选的提示词扩写模型，官方模板里默认关着。

不用登录的替代来源还没验证：`Comfy-Org/Krea-2` 里有同名同大小的文本编码器，`Comfy-Org/flux2-dev` 里有同名的 VAE，但 sha256 和官方仓库里的不一样。为了实验干净，先用官方那三个文件。

### 2. 先用官方模板跑通

打开 ComfyUI（http://127.0.0.1:8188 ），在模板里搜“FLUX 3 Image Klein 蒸馏版：图像编辑”。模板文件名是 `image_flux3_klein_distilled_image_edit`，这版 ComfyUI（v0.48.0）已经自带。

### 3. 写实验脚本，和 FLUX.1 Fill 同图对比

- 新写一个独立脚本，复用 `clothes_swap.py` 里和 ComfyUI 通信的函数，不改现有流水线。
- 节点和参数取自官方模板：
  - `UNETLoader`、`CLIPLoader`（type 选 `flux3`）、`VAELoader`（`flux2-vae.safetensors`）
  - `CLIPTextEncode` 写提示词
  - `ReferenceMultiLatent`（`resize`，1 MP），正面和负面条件都要接上参考图
  - `KSampler`：16 步，cfg 1，euler / simple
- 提示词写法（模板里的说明）：把修改写进一句对结果的完整描述里，用 `<ref_image_0>` 指代输入图。例如 `In <ref_image_0>, replace the white t-shirt with a red and black plaid flannel shirt`。
- 对比用例，都用 `examples/clothes_swap/` 里的两张虚构人物：
  - 同类替换：T 恤换成红黑格子衬衫，看质量和现在差多少。
  - 变长：T 恤换成长袖衬衫，半身裙换成及踝长裙。这是现在做不到的。
  - 参考图换装：再给一张衣服的图，让它照着换。
- 要看的三件事：
  - 衣服有没有按描述换。
  - 脸和背景变没变。它是整图重新生成，不保证衣服以外的像素不变。
  - 每张图的耗时和内存占用。
- 如果脸和背景会变：加一步“按蒙版贴回原图”。蒙版用 SAM3 在原图和结果图上各识别一次，再取并集，这样变长的部分也在蒙版里。

### 4. 备选

FLUX 3 Klein 效果不理想的话，下一个试 Qwen-Image-2.1：约 17GB，文生图和编辑合一，非商用许可，仓库是 `Comfy-Org/Qwen-Image-2.1`，不用登录。
