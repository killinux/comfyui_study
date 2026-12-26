"""视频过渡：输入换装前、换装后的两段视频，输出一段从“换装前”逐渐变成“换装后”的视频。

两段视频按时间对齐、同时播放：开头是换装前的画面，从 --start 开始用 --duration 这么长的时间逐渐过渡，
之后是换装后的画面。视频换装的结果只改了衣服，所以用默认的淡化（fade）时，看起来就是衣服慢慢变成新的。

在 E:\\code\\othercode\\comfyui_study 下运行：
  .venv\\Scripts\\python.exe transition\\video_transition.py 换装前.mp4 换装后.mp4
  .venv\\Scripts\\python.exe transition\\video_transition.py 换装前.mp4 换装后.mp4 --mode wipe-right --line 3
  .venv\\Scripts\\python.exe transition\\video_transition.py 换装前.mp4 换装后.mp4 --start 1 --duration 2 -o out.mp4

视频换装 Demo 的每个任务目录（outputs\\vswap_demo\\任务号\\）里，clip.mp4 是换装前，result.mp4 是换装后。
没写 -o 时，结果存到 outputs\\transition\\，名字是 前_to_后_方式.mp4。

过渡方式（--mode）：
  fade        整幅画面一起淡化过去（默认）
  wipe-right  一条边界从左往右扫，扫过的地方换成换装后；还有 wipe-left、wipe-down、wipe-up
  iris        从画面中心向外扩开

其他说明：
  - 两段视频的尺寸、帧率可以不一样：画面等比缩放、居中裁剪到输出尺寸（默认用换装后的尺寸），
    帧率默认取两段里高的那个，每个时刻各取“时间不晚于它的最后一帧”。
  - 输出的长度是两段里短的那段。
  - 声音默认用换装后那段的；它没有声音就用换装前的（--audio 可以指定，none 是不要声音）。
  - --start、--duration 可以写秒数（1.5），也可以写占总长度的百分比（20%）。
"""
import argparse
import sys
import time
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from PIL import Image

import blend

OUT_DIR = Path(__file__).resolve().parent.parent / "outputs" / "transition"   # 没写 -o 时结果放这里


def upright(frame):
    """解码出的一帧转成正着的 RGB 图片：手机竖拍的视频画面是横着存的，靠旋转信息摆正。"""
    img = frame.to_image()
    k = int(round(frame.rotation // 90)) % 4 if frame.rotation else 0
    turns = (None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270)
    return img.transpose(turns[k]) if k else img


def probe(path):
    """一段视频的基本信息：摆正后的宽高、帧率、时长（秒）、有没有声音。"""
    try:
        with av.open(str(path)) as c:
            if not c.streams.video:
                sys.exit(f"这个文件里没有视频画面：{path}")
            if c.format.name.endswith("_pipe") or c.format.name == "image2":
                sys.exit(f"{path} 是一张图片。两张图片之间的过渡请用 image_transition.py")
            vs = c.streams.video[0]
            rate = vs.average_rate or vs.guessed_rate or Fraction(25)
            first = upright(next(c.decode(vs)))
            if vs.duration and vs.time_base:
                seconds = float(vs.duration * vs.time_base)
            elif c.duration:
                seconds = c.duration / av.time_base
            elif vs.frames:
                seconds = vs.frames / float(rate)
            else:   # 文件里没记时长：数一遍帧
                seconds = (1 + sum(1 for _ in c.decode(vs))) / float(rate)
            return {"width": first.width, "height": first.height, "rate": Fraction(rate), "seconds": seconds,
                    "audio": bool(c.streams.audio)}
    except (av.error.FFmpegError, OSError, StopIteration):
        sys.exit(f"这个文件不是能识别的视频：{path}")


class Reader:
    """按时间取帧：at(t) 返回时间不晚于 t 的最后一帧，已经缩放、裁剪到输出尺寸（uint8 数组）。只能往后取。"""

    def __init__(self, path, size):
        self.c = av.open(str(path))
        self.vs = self.c.streams.video[0]
        self.vs.codec_context.thread_type = "AUTO"
        self.frames = self.c.decode(self.vs)
        self.size, self.rate = size, float(self.vs.average_rate or 25)
        self.first_time, self.index = None, 0
        self.cur = self.cur_array = self.next = None
        self.next_time = 0.0
        self.pull()

    def pull(self):
        frame = next(self.frames, None)
        if frame is not None:
            t = frame.time if frame.time is not None else self.index / self.rate
            if self.first_time is None:
                self.first_time = t   # 有些文件第一帧不是从 0 开始，统一减掉
            self.next_time = t - self.first_time
            self.index += 1
        self.next = frame

    def at(self, t):
        while self.next is not None and self.next_time <= t + 1e-4:
            self.cur, self.cur_array = self.next, None
            self.pull()
        if self.cur_array is None:   # 只转换真正用到的帧（输入帧率比输出高时，中间的帧直接跳过）
            self.cur_array = np.asarray(blend.fit(upright(self.cur), self.size).convert("RGB"))
        return self.cur_array

    def close(self):
        self.c.close()


def seconds_of(text, total, name):
    """把 1.5 或 20% 这样的写法换成秒数。"""
    try:
        value = float(text[:-1]) / 100 * total if text.endswith("%") else float(text)
    except ValueError:
        sys.exit(f"{name} 要写秒数（比如 1.5）或者百分比（比如 20%）")
    if value < 0:
        sys.exit(f"{name} 不能是负数")
    return value


def main():
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("before", help="换装前的视频")
    ap.add_argument("after", help="换装后的视频")
    ap.add_argument("-o", "--out", help="输出文件（mp4）。默认是 outputs\\transition\\前_to_后_方式.mp4")
    ap.add_argument("--mode", choices=blend.MODES, default="fade", help="过渡方式，默认 fade")
    ap.add_argument("--start", default="20%", help="从什么时候开始过渡：秒数或百分比，默认 20%%")
    ap.add_argument("--duration", default="60%", help="过渡用多长时间：秒数或百分比，默认 60%%")
    ap.add_argument("--ease", choices=blend.EASES, default="smooth", help="快慢：smooth 两头慢中间快（默认）、linear 匀速")
    ap.add_argument("--soft", type=float, default=0.08, help="wipe / iris 边界的柔和程度（占画面的比例），默认 0.08")
    ap.add_argument("--line", type=int, default=0, help="在 wipe / iris 的边界上画一条这么多像素宽的白线，默认不画")
    ap.add_argument("--reverse", action="store_true", help="反过来：从换装后过渡到换装前")
    ap.add_argument("--fps", type=float, help="输出帧率，默认取两段里高的那个")
    ap.add_argument("--size", default="after", help="输出尺寸：after（默认，换装后的尺寸）、before，或者 宽x高（比如 832x480）")
    ap.add_argument("--audio", choices=("auto", "after", "before", "none"), default="auto",
                    help="声音用哪一段的：auto（默认，换装后的，没有就用换装前的）、after、before、none")
    ap.add_argument("--crf", type=int, default=16, help="画质，越小越好、文件越大，默认 16")
    a = ap.parse_args()

    before, after = Path(a.before), Path(a.after)
    for p in (before, after):
        if not p.is_file():
            ap.error(f"找不到文件：{p}")
    info = {"before": probe(before), "after": probe(after)}
    if a.size in info:
        width, height = info[a.size]["width"], info[a.size]["height"]
    else:
        try:
            width, height = (int(v) for v in a.size.lower().split("x"))
        except ValueError:
            ap.error("--size 写 after、before，或者 宽x高（比如 832x480）")
    width, height = blend.even(width), blend.even(height)
    rate = Fraction(a.fps).limit_denominator(1001) if a.fps else max(info["before"]["rate"], info["after"]["rate"])
    total = min(info["before"]["seconds"], info["after"]["seconds"])
    count = max(1, round(total * rate))
    start = min(seconds_of(a.start, total, "--start"), total)
    duration = min(seconds_of(a.duration, total, "--duration"), total - start)

    audio_from = {"none": None, "after": after, "before": before,
                  "auto": after if info["after"]["audio"] else before if info["before"]["audio"] else None}[a.audio]
    if audio_from and not info["after" if audio_from == after else "before"]["audio"]:
        print(f"    {audio_from.name} 里没有声音，输出不带声音")
        audio_from = None
    first, second = (after, before) if a.reverse else (before, after)   # 画面从 first 过渡到 second
    out = Path(a.out) if a.out else OUT_DIR / f"{first.stem}_to_{second.stem}_{a.mode}.mp4"
    if out.resolve() in (before.resolve(), after.resolve()):
        ap.error("输出文件不能和输入是同一个")
    out.parent.mkdir(parents=True, exist_ok=True)

    print(f"{first.name} → {second.name}  {width}x{height}  {float(rate):g} 帧/秒  {count} 帧（{total:.2f} 秒）")
    print(f"    {a.mode}：第 {start:.2f} 秒开始，用 {duration:.2f} 秒过渡"
          + (f"；声音用 {audio_from.name} 的" if audio_from else "；没有声音"))
    began = time.time()
    readers = Reader(first, (width, height)), Reader(second, (width, height))
    blender = blend.Blender(width, height, a.mode, a.soft, a.line)
    sound = blend.audio_frames(audio_from, count / rate) if audio_from else iter(())
    pending = next(sound, None)
    with blend.VideoOut(out, width, height, rate, a.crf, audio=pending is not None) as video:
        for n in range(count):
            t = float(n / rate)
            p = blend.ease((t - start) / duration, a.ease) if duration > 0 else float(t >= start)
            # 过渡开始前、结束后只需要其中一段的画面，但两段都要按时间往前读，保持对齐
            x, y = readers[0].at(t), readers[1].at(t)
            video.write(blender.blend(x, y, p))
            while pending is not None and pending.pts / blend.AUDIO_RATE <= t + 0.5:   # 声音和画面交替着写
                video.write_audio(pending)
                pending = next(sound, None)
            if count >= 50 and (n + 1) % (count // 5) == 0:
                print(f"    {n + 1}/{count} 帧", flush=True)
        while pending is not None:
            video.write_audio(pending)
            pending = next(sound, None)
    for r in readers:
        r.close()
    print(f"    已保存：{out}（{out.stat().st_size / 1e6:.1f} MB，用时 {time.time() - began:.1f} 秒）")


if __name__ == "__main__":
    main()
