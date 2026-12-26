"""图片过渡：输入换装前、换装后的两张图片，输出一段从“换装前”逐渐变成“换装后”的小视频（也可以是 GIF / WebP 动图）。

时间线：先停在换装前（--hold 秒），再用 --duration 秒逐渐过渡，最后停在换装后（--hold 秒）。
加 --loop 会再过渡回换装前，首尾接得上，适合循环播放。

在 E:\\code\\othercode\\comfyui_study 下运行：
  .venv\\Scripts\\python.exe transition\\image_transition.py 换装前.png 换装后.png
  .venv\\Scripts\\python.exe transition\\image_transition.py 换装前.png 换装后.png --mode wipe-right --line 3
  .venv\\Scripts\\python.exe transition\\image_transition.py 换装前.png 换装后.png -o out.gif --loop

输出格式看 -o 的扩展名（没写 -o 时存成 outputs\\transition\\前_to_后_方式.mp4）：
  .mp4   h264 视频（默认），每秒 30 帧，画质最好
  .webp  动图，每秒 15 帧，最长边默认缩到 720；文件最小，画质比 GIF 好得多
  .gif   动图，每秒 15 帧，最长边默认缩到 540；GIF 只有 256 色，文件也大，只在必须用 GIF 的地方用

过渡方式（--mode）和视频版一样：fade（默认，整幅淡化）、wipe-right / wipe-left / wipe-down / wipe-up（边界扫过）、
iris（从中心扩开）。两张图片尺寸不一样时，等比缩放、居中裁剪到输出尺寸（默认用换装后的尺寸）。
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

import blend

ANIMATED = {".gif": "GIF", ".webp": "WEBP"}
MAX_SIDE = {".gif": 540, ".webp": 720}   # 动图默认的最长边；mp4 不限制
OUT_DIR = Path(__file__).resolve().parent.parent / "outputs" / "transition"   # 没写 -o 时结果放这里


def load(path):
    """读图片：按 EXIF 摆正；带透明的图铺在白底上。"""
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            if im.mode in ("RGBA", "LA", "P"):
                im = im.convert("RGBA")
                base = Image.new("RGB", im.size, "white")
                base.paste(im, mask=im.getchannel("A"))
                return base
            return im.convert("RGB")
    except (OSError, ValueError):
        sys.exit(f"这个文件不是能识别的图片：{path}")


def main():
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("before", help="换装前的图片")
    ap.add_argument("after", help="换装后的图片")
    ap.add_argument("-o", "--out", help="输出文件：.mp4、.webp 或 .gif。默认是 outputs\\transition\\前_to_后_方式.mp4")
    ap.add_argument("--mode", choices=blend.MODES, default="fade", help="过渡方式，默认 fade")
    ap.add_argument("--hold", type=float, default=1.0, help="开头、结尾各停多少秒，默认 1")
    ap.add_argument("--duration", type=float, default=2.0, help="过渡用多少秒，默认 2")
    ap.add_argument("--ease", choices=blend.EASES, default="smooth", help="快慢：smooth 两头慢中间快（默认）、linear 匀速")
    ap.add_argument("--soft", type=float, default=0.08, help="wipe / iris 边界的柔和程度（占画面的比例），默认 0.08")
    ap.add_argument("--line", type=int, default=0, help="在 wipe / iris 的边界上画一条这么多像素宽的白线，默认不画")
    ap.add_argument("--reverse", action="store_true", help="反过来：从换装后过渡到换装前")
    ap.add_argument("--loop", action="store_true", help="过渡过去之后再过渡回来，适合循环播放")
    ap.add_argument("--fps", type=float, help="帧率，默认 mp4 是 30，gif / webp 是 15")
    ap.add_argument("--size", default="after", help="输出尺寸：after（默认，换装后的尺寸）、before，或者 宽x高")
    ap.add_argument("--max-side", type=int, help="最长边不超过多少像素。mp4 默认不限制，webp 默认 720，gif 默认 540")
    ap.add_argument("--crf", type=int, default=16, help="mp4 的画质，越小越好、文件越大，默认 16")
    a = ap.parse_args()

    before, after = Path(a.before), Path(a.after)
    for p in (before, after):
        if not p.is_file():
            ap.error(f"找不到文件：{p}")
    if a.hold < 0 or a.duration <= 0:
        ap.error("--hold 不能是负数，--duration 要大于 0")
    first, second = (after, before) if a.reverse else (before, after)   # 画面从 first 过渡到 second
    out = Path(a.out) if a.out else OUT_DIR / f"{first.stem}_to_{second.stem}_{a.mode}.mp4"
    kind = out.suffix.lower()
    if kind != ".mp4" and kind not in ANIMATED:
        ap.error("输出文件的扩展名要是 .mp4、.gif 或 .webp")
    if out.resolve() in (before.resolve(), after.resolve()):
        ap.error("输出文件不能和输入是同一个")

    images = {"before": load(before), "after": load(after)}
    if a.size in images:
        width, height = images[a.size].size
    else:
        try:
            width, height = (int(v) for v in a.size.lower().split("x"))
        except ValueError:
            ap.error("--size 写 after、before，或者 宽x高（比如 1024x1536）")
    width, height = blend.limit_side(width, height, a.max_side or MAX_SIDE.get(kind))
    if kind == ".mp4":
        width, height = blend.even(width), blend.even(height)
    fps = a.fps or (30 if kind == ".mp4" else 15)
    x = np.asarray(blend.fit(images["after" if a.reverse else "before"], (width, height)))
    y = np.asarray(blend.fit(images["before" if a.reverse else "after"], (width, height)))

    # 时间线：停在 x → 过渡 → 停在 y（→ 过渡回去）。steps 里是（进度, 这一帧显示多少帧的时间）
    hold, moving = round(a.hold * fps), max(1, round(a.duration * fps))
    forward = [blend.ease(i / (moving + 1), a.ease) for i in range(1, moving + 1)]
    steps = [(0.0, hold)] + [(p, 1) for p in forward] + [(1.0, hold)]
    if a.loop:
        steps += [(p, 1) for p in reversed(forward)]
    steps = [(p, n) for p, n in steps if n > 0]
    total = sum(n for _, n in steps)
    blender = blend.Blender(width, height, a.mode, a.soft, a.line)
    print(f"{first.name} → {second.name}  {width}x{height}  {fps:g} 帧/秒  {total} 帧（{total / fps:.2f} 秒）  {a.mode}"
          + ("，来回循环" if a.loop else ""))

    out.parent.mkdir(parents=True, exist_ok=True)
    if kind == ".mp4":
        with blend.VideoOut(out, width, height, fps, a.crf) as video:
            for p, n in steps:
                frame = blender.blend(x, y, p)
                for _ in range(n):
                    video.write(frame)
    else:   # 动图：停着不动的那一段只存一帧，显示时间拉长，文件小很多
        frames = [Image.fromarray(blender.blend(x, y, p)) for p, _ in steps]
        durations = [round(1000 * n / fps) for _, n in steps]
        if kind == ".gif":   # GIF 只有 256 色。不加抖动（那些小噪点）文件能小三分之二，过渡也更干净
            frames = [f.quantize(256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE) for f in frames]
            durations = [max(20, round(d / 10) * 10) for d in durations]   # GIF 的时间以 10 毫秒为单位，先凑整
        options = {"quality": 85, "method": 4} if kind == ".webp" else {"optimize": False, "disposal": 1}
        frames[0].save(out, format=ANIMATED[kind], save_all=True, append_images=frames[1:], duration=durations,
                       loop=0, **options)
    print(f"    已保存：{out}（{out.stat().st_size / 1e6:.2f} MB）")


if __name__ == "__main__":
    main()
