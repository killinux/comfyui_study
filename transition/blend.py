"""过渡效果的公共部分（video_transition.py 和 image_transition.py 共用）：

  - Blender：两幅同样大小的画面按进度 p 混合。p = 0 全是前一幅，p = 1 全是后一幅，中间逐渐过渡；
  - ease：进度的快慢曲线；
  - fit：把图片等比缩放、居中裁剪到指定尺寸；
  - VideoOut：把一帧一帧的画面（可以带声音）写成 h264 的 mp4。

只用 numpy、Pillow 和 PyAV，都在项目的 .venv 里，不需要 ComfyUI，也不用显卡。
"""
from fractions import Fraction

import av
import numpy as np
from PIL import Image

MODES = ("fade", "wipe-right", "wipe-left", "wipe-down", "wipe-up", "iris")
EASES = ("smooth", "linear", "in", "out")
AUDIO_RATE = 48000


def ease(p, kind="smooth"):
    """把线性的进度 p（0–1）换成有快慢变化的进度。smooth：两头慢、中间快；in：先慢后快；out：先快后慢。"""
    p = min(max(p, 0.0), 1.0)
    if kind == "smooth":
        return p * p * (3 - 2 * p)
    if kind == "in":
        return p * p
    if kind == "out":
        return 1 - (1 - p) ** 2
    return p


def fit(img, size):
    """等比缩放到刚好盖住 size，再居中裁掉多出来的部分。两个输入比例不一样时，画面不会被拉变形。"""
    if img.size == tuple(size):
        return img
    w, h = size
    scale = max(w / img.width, h / img.height)
    img = img.resize((max(w, round(img.width * scale)), max(h, round(img.height * scale))), Image.LANCZOS)
    left, top = (img.width - w) // 2, (img.height - h) // 2
    return img.crop((left, top, left + w, top + h))


def even(n):
    """h264（yuv420p）要求宽高是偶数。"""
    return max(2, int(n) // 2 * 2)


def limit_side(width, height, max_side):
    """最长边不超过 max_side（不放大），保持比例。"""
    if not max_side or max(width, height) <= max_side:
        return width, height
    scale = max_side / max(width, height)
    return max(2, round(width * scale)), max(2, round(height * scale))


class Blender:
    """按模式混合两幅画面。

    fade：整幅画面一起从前一幅淡化到后一幅。
    wipe-right / left / down / up：一条边界扫过画面，扫过的地方换成后一幅（right 是从左往右扫）。
    iris：从画面中心向外扩开。
    soft 是边界的柔和程度（占画面宽、高或半径的比例），line 大于 0 时在边界上画一条这么多像素宽的白线。
    """

    def __init__(self, width, height, mode="fade", soft=0.08, line=0):
        if mode not in MODES:
            raise ValueError(f"没有这种过渡：{mode}")
        self.soft, self.line = max(float(soft), 1e-4), line
        x = (np.arange(width, dtype=np.float32) + 0.5) / width
        y = ((np.arange(height, dtype=np.float32) + 0.5) / height)[:, None]
        # where：每个像素在“扫过的方向”上的位置（0–1），边界到了这个位置，这个像素就换成后一幅
        if mode == "fade":
            self.where, self.span = None, 0
        elif mode == "wipe-right":
            self.where, self.span = np.broadcast_to(x, (height, width)), width
        elif mode == "wipe-left":
            self.where, self.span = np.broadcast_to(1 - x, (height, width)), width
        elif mode == "wipe-down":
            self.where, self.span = np.broadcast_to(y, (height, width)), height
        elif mode == "wipe-up":
            self.where, self.span = np.broadcast_to(1 - y, (height, width)), height
        else:   # iris：离中心的距离，角上最远
            r = np.hypot((x - 0.5) * width, (y - 0.5) * height)
            self.where, self.span = r / r.max(), float(r.max())
        if self.where is not None:
            self.where = np.ascontiguousarray(self.where, dtype=np.float32)

    def blend(self, before, after, p):
        """before、after 是 uint8 的 (高, 宽, 3) 数组，p 是进度（0–1）。返回混合后的数组。"""
        if p <= 0:
            return before
        if p >= 1:
            return after
        b, a = before.astype(np.uint16), after.astype(np.uint16)
        if self.where is None:
            w = int(round(p * 256))
            return ((b * (256 - w) + a * w) >> 8).astype(np.uint8)
        pos = p * (1 + self.soft)   # 边界的位置：从 0 走到 1 + soft，这样开头全是前一幅，结尾全是后一幅
        alpha = np.clip((pos - self.where) / self.soft, 0.0, 1.0)
        w = np.rint(alpha * 256).astype(np.uint16)[..., None]
        out = ((b * (256 - w) + a * w) >> 8).astype(np.uint8)
        if self.line:
            center = pos - self.soft / 2    # 两幅各占一半的地方
            out[np.abs(self.where - center) * self.span < self.line / 2] = 255
        return out


class VideoOut:
    """写 h264 的 mp4。write(画面) 按顺序写每一帧；有声音时，把 audio_frames() 给的声音帧交给 write_audio()。"""

    def __init__(self, path, width, height, fps, crf=16, audio=False):
        self.rate = Fraction(fps).limit_denominator(1001)
        self.c = av.open(str(path), "w")
        self.v = self.c.add_stream("libx264", rate=self.rate, options={"crf": str(crf), "preset": "medium"})
        self.v.codec_context.width, self.v.codec_context.height = width, height
        self.v.codec_context.pix_fmt = "yuv420p"
        self.a = self.c.add_stream("aac", rate=AUDIO_RATE, layout="stereo") if audio else None
        self.count = 0

    def write(self, array):
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(array), format="rgb24")
        frame.pts, frame.time_base = self.count, 1 / self.rate
        self.count += 1
        for packet in self.v.encode(frame):
            self.c.mux(packet)

    def write_audio(self, frame):
        for packet in self.a.encode(frame):
            self.c.mux(packet)

    def close(self):
        for stream in (self.v, self.a):
            if stream is not None:
                for packet in stream.encode(None):
                    self.c.mux(packet)
        self.c.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def audio_frames(path, seconds):
    """把一个文件里前 seconds 秒的声音转成 48kHz 立体声，按 AAC 要的大小（每帧 1024 个样本）一帧一帧给出来。"""
    with av.open(str(path)) as c:
        if not c.streams.audio:
            return
        resampler = av.AudioResampler(format="fltp", layout="stereo", rate=AUDIO_RATE, frame_size=1024)
        total, pts = round(seconds * AUDIO_RATE), 0

        def stamped(frames):
            nonlocal pts
            for out in frames:
                if pts >= total:
                    return
                out.pts, out.time_base, out.sample_rate = pts, Fraction(1, AUDIO_RATE), AUDIO_RATE
                pts += out.samples
                yield out

        for frame in c.decode(c.streams.audio[0]):
            if pts >= total:
                return
            yield from stamped(resampler.resample(frame))
        yield from stamped(resampler.resample(None))
