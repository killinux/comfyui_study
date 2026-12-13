# TODO

## 实验 FLUX 3 Image Klein（指令编辑）做换装

状态（2026-12-13）：模型已下载，官方模板的流程已跑通，并做成了网页 Demo 的“指令编辑”页面（`demos/edit.py`）。同类替换和“变长”都试过，效果很好。还没做：参考图换装、逐像素检查脸和背景的变化、贴回原图。

**为什么要试。** 现在的流水线只能在蒙版里重画，所以衣服变不长（短袖改长袖、短裙改长裙都不行）。FLUX 3 Image Klein 是指令编辑模型：给一张图加一句话就能改，不靠蒙版圈定范围，还能再给一张衣服的参考图。它的模型本体只有 5.8GB，能整个放进 16GB 显存；现在的 FLUX.1 Fill 是 23.8GB，放不进去。

### 1. 下载（共约 11GB）：已完成

| 文件 | 大小 | 放到 |
|---|---|---|
| `diffusion_models/flux3-image-klein-int8-convrot.safetensors` | 5.83GB | `ComfyUI\models\diffusion_models\` |
| `text_encoders/qwen3vl_4b_int8_convrot.safetensors` | 4.86GB | `ComfyUI\models\text_encoders\` |
| `vae/flux2-vae.safetensors` | 0.34GB | `ComfyUI\models\vae\` |

这个仓库在 ModelScope 和 Hugging Face 上都要登录申请（FLUX Kommunity License），不登录时两边都不给下载，Hugging Face 连 sha256 都隐藏。2026-12-13 用下面的办法直连 ModelScope 下完，约 30 MB/s，三个文件一共 7 分钟：

1. 用自己的账号打开 https://www.modelscope.cn/models/black-forest-labs/flux-3-image-klein-comfy ，申请访问。光有令牌不够，没申请时接口返回“获取模型目录树失败”。
2. 批准后，在 https://www.modelscope.cn/my/myaccesstoken 复制访问令牌。
3. 把令牌设成环境变量再运行 `fetch_model.py`。它会登录 ModelScope、直连下载，用 ModelScope 的 sha256 校验，并核对文件大小和 Hugging Face 公布的一致。文件已经在的话只校验、不下载：

```bat
set MODELSCOPE_API_TOKEN=你的访问令牌
.venv\Scripts\python.exe fetch_model.py black-forest-labs/flux-3-image-klein-comfy diffusion_models/flux3-image-klein-int8-convrot.safetensors diffusion_models
.venv\Scripts\python.exe fetch_model.py black-forest-labs/flux-3-image-klein-comfy text_encoders/qwen3vl_4b_int8_convrot.safetensors text_encoders
.venv\Scripts\python.exe fetch_model.py black-forest-labs/flux-3-image-klein-comfy vae/flux2-vae.safetensors vae
```

仓库里的其他文件第一次实验都不需要：

- `*-bf16`：要 24GB 以上显存。
- `*-nvfp4`：40 系显卡没有 FP4 硬件加速。
- `*-base-*`：未蒸馏的版本，要 50 步、cfg 3.5，慢好几倍。想比质量时再下。
- `qwen3.5_9b_flux3_prompt_upsampler_*`：可选的提示词扩写模型。注意官方模板里默认是**开着**的（见第 2 步）。

不用登录的替代来源还没验证：`Comfy-Org/Krea-2` 里有同名同大小的文本编码器，`Comfy-Org/flux2-dev` 里有同名的 VAE，但 sha256 和官方仓库里的不一样。为了实验干净，先用官方那三个文件。

### 2. 先用官方模板跑通：已完成

打开 ComfyUI（http://127.0.0.1:8188 ），在模板里搜“FLUX 3 Image Klein 蒸馏版：图像编辑”。模板文件名是 `image_flux3_klein_distilled_image_edit`，这版 ComfyUI（v0.48.0）已经自带。

- 模板里的开关（`ComfySwitchNode`）默认是 `False`，选的是提示词扩写模型（`TextGenerateV2`）那一路，所以没下扩写模型时直接运行会报错。要么把开关改成 `True`（用画框 + 原提示词），要么像 Demo 那样把提示词直接接到 `CLIPTextEncode`。
- 2026-12-13 照模板的主干节点和参数，通过 API 跑通（扩写和画框都没用）。冷启动连加载 26 秒，之后每张约 11 秒，显存最多约 11.7GB。

### 3. 写实验脚本，和 FLUX.1 Fill 同图对比：部分完成

2026-12-13 的实测（`examples/flux3_klein/` 里有对比图）：

- 同类替换（T 恤 → 红黑格子短袖衬衫）和变长（T 恤 → 长袖衬衫，短裙 → 及踝长裙）都成功。肉眼看脸、项链、姿势和背景都没变。
- 中文提示词也能用；不写 `<ref_image_0>` 也能改对。
- 输出不是原图大小：参考图先缩到约 1 MP，再居中裁成 16 的倍数（832×1216 的原图输出 832×1232）。要贴回原图得先做同样的变换，`demos/edit.py` 的 `reference_view()` 就是这么对齐对比图的。
- 还没做：参考图换装；逐像素量一下脸和背景变了多少；按蒙版贴回原图；和 FLUX.1 Fill 的同图同种子对比。

下面是原来的计划：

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
