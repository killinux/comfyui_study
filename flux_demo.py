"""FLUX.1 一体化 checkpoint 文生图：通过 API 调用 ComfyUI 的最小示例

“一体化 checkpoint”是把扩散模型、文本编码器（T5-XXL + CLIP-L）和 VAE 打包在一起的单个 .safetensors 文件，
放在 ComfyUI\\models\\checkpoints\\ 下，用 CheckpointLoaderSimple 一个节点就能全部加载。
社区里基于 FLUX.1 dev 微调的模型大多是这种格式。

在 E:\\code\\othercode\\comfyui_study 下运行（ComfyUI 没开会自动在后台启动，跑完自动关闭）：
    .venv\\Scripts\\python.exe flux_demo.py "a lighthouse on a rocky coast at dusk"
    .venv\\Scripts\\python.exe flux_demo.py "..." --ckpt 文件名.safetensors --size 1024x1024 --steps 24 --seed 42

不写 --ckpt 时，checkpoints 目录里文件名带 flux 的只有一个就用它。结果保存在 outputs\\flux_demo\\。
这个脚本只做文生图，和换装流水线（clothes_swap.py）没有关系，只借用了它和 ComfyUI 通信的那几个函数。
"""
import argparse
import random
import sys
from pathlib import Path

import clothes_swap as cs

OUT_DIR = Path(__file__).resolve().parent / "outputs" / "flux_demo"


def pick_checkpoint(info, wanted):
    options = cs.combo_options(info, "CheckpointLoaderSimple", "ckpt_name")
    if wanted:
        if wanted not in options:
            raise cs.SwapError(f"checkpoints 目录里没有 {wanted}。现有的：\n  " + "\n  ".join(options))
        return wanted
    flux = [o for o in options if "flux" in o.lower()]
    if len(flux) != 1:
        raise cs.SwapError("请用 --ckpt 指定模型文件。checkpoints 目录里现有的：\n  " + "\n  ".join(options))
    return flux[0]


def build_nodes(ckpt, prompt, width, height, seed, steps, guidance):
    n = {}
    cs.node(n, "1", "CheckpointLoaderSimple", "加载一体化 checkpoint", ckpt_name=ckpt)
    cs.node(n, "2", "CLIPTextEncode", "提示词（英文）", clip=["1", 1], text=prompt)
    cs.node(n, "3", "FluxGuidance", "引导强度", conditioning=["2", 0], guidance=guidance)
    cs.node(n, "4", "ConditioningZeroOut", "空负面条件（cfg=1 用不到）", conditioning=["2", 0])
    cs.node(n, "5", "EmptySD3LatentImage", "空白潜变量（16 通道）", width=width, height=height, batch_size=1)
    cs.node(n, "6", "KSampler", "采样", model=["1", 0], seed=seed, steps=steps, cfg=1.0, sampler_name="euler",
            scheduler="simple", positive=["3", 0], negative=["4", 0], latent_image=["5", 0], denoise=1.0)
    # 分块解码：采样完显存里还放着模型，整张解码容易让 Windows 把显存溢出到内存
    cs.node(n, "7", "VAEDecodeTiled", "分块解码", samples=["6", 0], vae=["1", 2], tile_size=512, overlap=64,
            temporal_size=64, temporal_overlap=8)
    cs.node(n, "8", "SaveImage", "保存", images=["7", 0], filename_prefix="flux_demo/img")
    return n


def main():
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt", help="提示词（英文）")
    ap.add_argument("--ckpt", help="checkpoints 目录下的文件名")
    ap.add_argument("--size", default="832x1216", help="宽x高，都要是 16 的倍数，默认 832x1216")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--guidance", type=float, default=3.5, help="FLUX 引导强度，文生图常用 3.5")
    ap.add_argument("--seed", type=int, help="不填则随机")
    a = ap.parse_args()
    try:
        width, height = (int(v) for v in a.size.lower().split("x"))
    except ValueError:
        ap.error("--size 的格式是 宽x高，比如 832x1216")
    if width % 16 or height % 16:
        ap.error("--size 的宽和高都要是 16 的倍数")
    seed = a.seed if a.seed is not None else random.randrange(2**32)

    proc = None
    try:
        proc = None if cs.server_up() else cs.start_server()
        ckpt = pick_checkpoint(cs.api("/object_info/CheckpointLoaderSimple", timeout=120), a.ckpt)
        print(f"模型：{ckpt}\n尺寸 {width}x{height}，{a.steps} 步，guidance {a.guidance}，seed {seed}", flush=True)
        outputs = cs.run(build_nodes(ckpt, a.prompt, width, height, seed, a.steps, a.guidance), "文生图")
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        dest = OUT_DIR / f"{cs.slug(a.prompt, 6)}_{seed}.png"
        cs.fetch_output(outputs["8"]["images"][0], dest)
        print(f"已保存：{dest}")
    except cs.SwapError as e:
        sys.exit(str(e))
    finally:
        if proc:
            cs.stop_server(proc)


if __name__ == "__main__":
    main()
