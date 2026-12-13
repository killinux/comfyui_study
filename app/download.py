"""下载 models.json 里登记的模型文件，放进 ComfyUI 的 models 目录。只用 Python 标准库。

在 app 目录下运行：
    python download.py --list         每个模型要哪些文件、有没有
    python download.py onereward      下载这个模型还缺的文件（SAM3 也算在内）
    python download.py all            下载全部模型还缺的文件
    python download.py klein --models-dir D:\\ComfyUI\\models    指定 models 目录（默认问正在运行的 ComfyUI，或按 config.json 找）

下载源按 ModelScope → hf-mirror → Hugging Face 的顺序试，前两个直连，最后一个走系统代理。
下载完用官方的 sha256 校验，校验通过才放到位；中断后重新运行会接着下载。

要登录申请的仓库（models.json 里标了 gated，比如 FLUX 3 Image Klein）：先用自己的账号在 ModelScope 的模型页申请访问，
批准后把 https://www.modelscope.cn/my/myaccesstoken 里的访问令牌设成环境变量再运行：
    set MODELSCOPE_API_TOKEN=你的访问令牌
"""
import argparse
import hashlib
import http.cookiejar
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import client
import pipeline
from client import SwapError

MB = 1 << 20
DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))
# 系统代理（Windows 的“代理设置”）；不看环境变量里的代理
SYSTEM_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler(
    getattr(urllib.request, "getproxies_registry", urllib.request.getproxies)()))
SOURCES = [  # (名字, 连接方式, 地址)
    ("modelscope", DIRECT, "https://www.modelscope.cn/api/v1/models/{repo}/repo?Revision=master&FilePath={path}"),
    ("hf-mirror", DIRECT, "https://hf-mirror.com/{repo}/resolve/main/{path}"),
    ("huggingface", SYSTEM_PROXY, "https://huggingface.co/{repo}/resolve/main/{path}"),
]
TREE_APIS = [(SYSTEM_PROXY, "https://huggingface.co/api/models/{repo}/tree/main"),
             (DIRECT, "https://hf-mirror.com/api/models/{repo}/tree/main")]
MODELSCOPE_LOGIN = "https://www.modelscope.cn/api/v1/login"
MODELSCOPE_FILES = "https://www.modelscope.cn/api/v1/models/{repo}/repo/files?Revision=master&Recursive=true"


def folder_path(folder, override):
    """ComfyUI 的 models 下某个目录的实际位置。"""
    if override:
        return Path(override) / folder
    if client.server_up():  # 正在运行的 ComfyUI 最清楚自己从哪里读模型
        try:
            named = [p for p in map(Path, client.api("/internal/folder_paths", timeout=30).get(folder, []))
                     if p.name == folder and p.is_dir()]
            if named:
                return named[0]
        except OSError:
            pass
    return client.locate_comfy()[0] / "models" / folder


def modelscope_login(token):
    """带着 ModelScope 登录状态的连接（要登录申请的仓库用）。"""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}),
                                         urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
    req = urllib.request.Request(MODELSCOPE_LOGIN, data=json.dumps({"AccessToken": token}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with opener.open(req, timeout=30) as r:
            if json.load(r).get("Success"):
                return opener
    except (OSError, ValueError) as e:
        raise SwapError(f"登录 ModelScope 失败：{e}")
    raise SwapError("登录 ModelScope 失败，请检查 MODELSCOPE_API_TOKEN")


def official_info(repo, path):
    """Hugging Face 公布的 (sha256, 字节数)。要登录申请的仓库不登录时 sha256 是隐藏的，这时返回 None。"""
    folder = path.rpartition("/")[0]
    errors = []
    for opener, template in TREE_APIS:
        url = template.format(repo=repo) + (f"/{urllib.parse.quote(folder)}" if folder else "")
        try:
            with opener.open(url, timeout=30) as r:
                entries = json.load(r)
        except (OSError, ValueError) as e:
            errors.append(f"{url}: {e}")
            continue
        for entry in entries:
            if entry.get("path") == path and "lfs" in entry:
                oid = entry["lfs"]["oid"]
                return (None if set(oid) == {"*"} else oid), entry["lfs"]["size"]
        raise SwapError(f"{repo} 里没有 {path}")
    raise SwapError("读不到 Hugging Face 上的文件信息：\n  " + "\n  ".join(errors))


def modelscope_info(opener, repo, path):
    """ModelScope 公布的 (sha256, 字节数)；要登录申请的仓库只有申请通过的账号才看得到。"""
    try:
        with opener.open(MODELSCOPE_FILES.format(repo=repo), timeout=30) as r:
            entries = (json.load(r).get("Data") or {}).get("Files") or []
    except (OSError, ValueError) as e:
        raise SwapError(f"ModelScope 不给看 {repo} 的文件列表（{e}）。\n请先用自己的账号在 "
                        f"https://www.modelscope.cn/models/{repo} 申请访问，批准后设置 MODELSCOPE_API_TOKEN 再运行")
    for entry in entries:
        if entry.get("Path") == path and entry.get("Sha256"):
            return entry["Sha256"].lower(), entry["Size"]
    raise SwapError(f"ModelScope 的 {repo} 里没有 {path}")


def fetch(opener, url, part, size):
    """下载到 .part 文件，已经下了一部分就接着下。"""
    have = part.stat().st_size if part.exists() else 0
    if have >= size:
        return
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    with opener.open(req, timeout=30) as r:
        if r.headers.get_content_type() in ("text/html", "application/json"):
            raise ValueError("返回的是网页，不是文件")
        if r.status == 206:
            total = r.headers.get("Content-Range", "").rpartition("/")[2]
        else:
            have = 0  # 服务器不支持续传，从头下
            total = r.headers.get("Content-Length")
        if total and total != "*" and int(total) != size:
            raise ValueError(f"文件大小是 {total} 字节，和官方的 {size} 不一样")
        done, start, last = have, time.time(), 0.0
        with open(part, "ab" if have else "wb") as f:
            while chunk := r.read(MB):
                f.write(chunk)
                done += len(chunk)
                now = time.time()
                if now - last >= 2:
                    rate = (done - have) / max(now - start, 1e-6)
                    print(f"\r  {done / size:6.1%}  {done / MB:,.0f}/{size / MB:,.0f} MB  {rate / MB:5.1f} MB/s"
                          f"  还要 {(size - done) / max(rate, 1):5.0f} 秒", end="", flush=True)
                    last = now
        print(f"\r  {done / MB:,.0f}/{size / MB:,.0f} MB，平均 {(done - have) / max(time.time() - start, 1e-6) / MB:.1f} MB/s"
              + " " * 30)
    if done != size:
        raise OSError(f"连接断了，只下了 {done}/{size} 字节")


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8 * MB):
            h.update(chunk)
    return h.hexdigest()


def download(name, info, dest_dir):
    repo, path = info["repo"], info["path"]
    token = os.environ.get("MODELSCOPE_API_TOKEN")
    modelscope = modelscope_login(token) if token else DIRECT
    sha, size = official_info(repo, path)
    if sha is None:
        if not token:
            raise SwapError(f"{repo} 要登录申请才能下载。请先用自己的账号在 https://www.modelscope.cn/models/{repo} "
                            "申请访问，批准后设置环境变量 MODELSCOPE_API_TOKEN 再运行")
        sha, listed = modelscope_info(modelscope, repo, path)
        if listed != size:
            raise SwapError(f"{name}：ModelScope 上是 {listed} 字节，Hugging Face 上是 {size} 字节，对不上，不下载")
    print(f"{name}：{size / MB:,.0f} MB → {dest_dir}", flush=True)
    dest_dir.mkdir(parents=True, exist_ok=True)
    part = dest_dir / (name + ".part")
    for source, opener, template in SOURCES:
        print(f"  从 {source} 下载 ...", flush=True)
        try:
            fetch(modelscope if source == "modelscope" else opener,
                  template.format(repo=repo, path=urllib.parse.quote(path)), part, size)
            break
        except (OSError, ValueError) as e:
            print(f"\n  {source} 不行：{e}")
    else:
        raise SwapError(f"{name}：几个下载源都失败了。重新运行会接着已下载的部分继续")
    print("  校验 sha256 ...", flush=True)
    if sha256_of(part) != sha:
        part.unlink()
        raise SwapError(f"{name}：sha256 对不上，已删除下载的文件，请重新运行")
    part.replace(dest_dir / name)
    print(f"  完成：{dest_dir / name}")


def main():
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="*", help="models.json 里的模型 id，或者 all")
    ap.add_argument("--list", action="store_true", help="只列出要哪些文件、有没有，不下载")
    ap.add_argument("--models-dir", help="ComfyUI 的 models 目录")
    a = ap.parse_args()
    if not (a.models or a.list):
        ap.error("请写要下载的模型 id（或 all），或者用 --list")
    try:
        client.load_config()
        models, _, files = pipeline.load_models()
        chosen = list(models.values()) if a.list or "all" in a.models else [pipeline.get_model(models, i) for i in a.models]
        wanted = {}  # 文件名 -> 放到哪个目录；几个模型共用的文件只算一次
        for m in chosen:
            if a.list:
                print(f"{m['id']}  {m['name']}")
            for folder, name in pipeline.needed_files(m):
                dest_dir = folder_path(folder, a.models_dir)
                have = (dest_dir / name).is_file()
                if a.list:
                    print(f"    {'有  ' if have else '缺  '}{folder}\\{name}  {files.get(name, {}).get('size', '')}")
                elif not have:
                    wanted[name] = dest_dir
        if a.list:
            return
        if not wanted:
            return print("文件都在，不用下载。")
        unknown = [name for name in wanted if name not in files]
        if unknown:
            raise SwapError("models.json 的 files 里没有登记这些文件的下载地址：" + "、".join(unknown))
        for name, dest_dir in wanted.items():
            download(name, files[name], dest_dir)
    except SwapError as e:
        sys.exit(str(e))
    except KeyboardInterrupt:
        sys.exit("\n已中断。重新运行会接着已下载的部分继续")


if __name__ == "__main__":
    main()
