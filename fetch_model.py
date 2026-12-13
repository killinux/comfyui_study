"""Download a model file into ComfyUI/models/<subfolder>/ from the fastest source, verified by sha256.

Usage (from E:\\code\\othercode\\comfyui_study):
    .venv\\Scripts\\python.exe fetch_model.py <hf_repo> <file_in_repo> <models_subfolder> [--source NAME]

Example:
    .venv\\Scripts\\python.exe fetch_model.py Comfy-Org/stable-diffusion-1.5 v1-5-pruned-emaonly-fp16.safetensors checkpoints

Sources are tried in this order (fastest first, as measured on this machine on 2026-12-12):
    modelscope   direct connection      ~12-19 MB/s  (only works if ModelScope hosts the same repo id)
    hf-mirror    direct connection      ~7 MB/s
    huggingface  Windows system proxy   ~2.5 MB/s
The expected sha256 and size come from the Hugging Face API, and the file is moved into place only
after its sha256 matches. An interrupted download resumes from the .part file, even from another source.

Gated repos, whose model page asks you to accept a license (e.g. black-forest-labs/flux-3-image-klein-comfy):
Hugging Face hides their sha256 from anonymous requests, and ModelScope neither lists nor serves their files.
Apply for access on the ModelScope model page with your account, then set MODELSCOPE_API_TOKEN to your access
token from https://www.modelscope.cn/my/myaccesstoken . The script then logs in to ModelScope, downloads from
there, and verifies against ModelScope's sha256 after checking that ModelScope's file size equals the one
Hugging Face shows.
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

MODELS_DIR = Path(__file__).resolve().parent / "ComfyUI" / "models"
DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))
# The proxy from Windows Internet Settings (direct if none is enabled). Environment proxy variables are ignored.
SYSTEM_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler(urllib.request.getproxies_registry()))

SOURCES = {  # with MODELSCOPE_API_TOKEN set, main() uses a logged-in opener for modelscope instead of DIRECT
    "modelscope": (DIRECT, "https://www.modelscope.cn/api/v1/models/{repo}/repo?Revision=master&FilePath={file}"),
    "hf-mirror": (DIRECT, "https://hf-mirror.com/{repo}/resolve/main/{file}"),
    "huggingface": (SYSTEM_PROXY, "https://huggingface.co/{repo}/resolve/main/{file}"),
}
TREE_APIS = [
    (SYSTEM_PROXY, "https://huggingface.co/api/models/{repo}/tree/main"),
    (DIRECT, "https://hf-mirror.com/api/models/{repo}/tree/main"),
]
MODELSCOPE_LOGIN = "https://www.modelscope.cn/api/v1/login"
MODELSCOPE_FILES = "https://www.modelscope.cn/api/v1/models/{repo}/repo/files?Revision=master&Recursive=true"
MB = 1 << 20


def modelscope_login(token):
    """Return a direct opener that carries the ModelScope session cookies for this access token."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}),
                                         urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
    req = urllib.request.Request(MODELSCOPE_LOGIN, data=json.dumps({"AccessToken": token}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with opener.open(req, timeout=30) as r:
            ok = json.load(r).get("Success")
    except (OSError, ValueError) as e:
        sys.exit(f"ModelScope login failed: {e}")
    if not ok:
        sys.exit("ModelScope login failed; check MODELSCOPE_API_TOKEN")
    return opener


def modelscope_lfs_info(opener, repo, file):
    """Return (sha256, size) from ModelScope's file list. A gated repo lists only for a logged-in account that
    has been granted access."""
    try:
        with opener.open(MODELSCOPE_FILES.format(repo=repo), timeout=30) as r:
            files = (json.load(r).get("Data") or {}).get("Files") or []
    except urllib.error.HTTPError as e:
        try:
            reason = json.load(e).get("Message")
        except ValueError:
            reason = e
        sys.exit(f"ModelScope did not list the files of {repo}: {reason}\n"
                 f"Apply for access on https://www.modelscope.cn/models/{repo} with your account, wait until it is "
                 "granted, and set MODELSCOPE_API_TOKEN")
    except (OSError, ValueError) as e:
        sys.exit(f"could not read the file list from ModelScope: {e}")
    for entry in files:
        if entry.get("Path") == file and entry.get("Sha256"):
            return entry["Sha256"].lower(), entry["Size"]
    sys.exit(f"{file} was not found in ModelScope's copy of {repo}")


def official_lfs_info(repo, file):
    """Return (sha256, size) from the Hugging Face tree API. For a gated repo Hugging Face masks the sha256 as
    64 '*' in anonymous answers (the size stays real); the sha256 is then returned as None."""
    directory = file.rpartition("/")[0]
    errors = []
    for opener, template in TREE_APIS:
        url = template.format(repo=repo) + (f"/{urllib.parse.quote(directory)}" if directory else "")
        try:
            with opener.open(url, timeout=30) as r:
                entries = json.load(r)
        except (OSError, ValueError) as e:
            errors.append(f"{url}: {e}")
            continue
        for entry in entries:
            if entry.get("path") == file:
                if "lfs" not in entry:
                    sys.exit(f"{file} is not an LFS file, so there is no sha256 to verify against")
                oid = entry["lfs"]["oid"]
                return (None if set(oid) == {"*"} else oid), entry["lfs"]["size"]
        sys.exit(f"{file} was not found in {repo}")
    sys.exit("could not read the file info from Hugging Face:\n  " + "\n  ".join(errors))


def fetch(opener, url, part, size):
    have = part.stat().st_size if part.exists() else 0
    if have >= size:
        return
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    with opener.open(req, timeout=30) as r:
        if r.headers.get_content_type() in ("text/html", "application/json"):
            raise ValueError("source returned a web page instead of the file")
        if r.status == 206:
            total = r.headers.get("Content-Range", "").rpartition("/")[2]
        else:
            have = 0  # the server ignored the Range header, start over
            total = r.headers.get("Content-Length")
        if total and total != "*" and int(total) != size:
            raise ValueError(f"source serves {total} bytes, expected {size}")
        done, start, last = have, time.time(), 0.0
        with open(part, "ab" if have else "wb") as f:
            while chunk := r.read(MB):
                f.write(chunk)
                done += len(chunk)
                now = time.time()
                if now - last >= 2:
                    rate = (done - have) / max(now - start, 1e-6)
                    print(f"\r  {done / size:6.1%}  {done / MB:,.0f}/{size / MB:,.0f} MB  {rate / MB:5.1f} MB/s"
                          f"  ETA {(size - done) / max(rate, 1):5.0f}s", end="", flush=True)
                    last = now
        rate = (done - have) / max(time.time() - start, 1e-6)
        print(f"\r  {done / MB:,.0f}/{size / MB:,.0f} MB at {rate / MB:.1f} MB/s" + " " * 30)
    if done != size:
        raise OSError(f"connection closed after {done} of {size} bytes")


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8 * MB):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repo", help="Hugging Face repo id, e.g. Comfy-Org/stable-diffusion-1.5")
    ap.add_argument("file", help="path of the file inside the repo")
    ap.add_argument("subfolder", help="folder under ComfyUI/models: checkpoints, vae, loras, diffusion_models, text_encoders, ...")
    ap.add_argument("--source", choices=SOURCES, help="use only this source")
    args = ap.parse_args()

    dest_dir = MODELS_DIR / args.subfolder
    if not dest_dir.is_dir():
        sys.exit(f"{dest_dir} does not exist")
    dest = dest_dir / Path(args.file).name
    part = dest.with_name(dest.name + ".part")

    token = os.environ.get("MODELSCOPE_API_TOKEN")
    modelscope = modelscope_login(token) if token else DIRECT

    sha, size = official_lfs_info(args.repo, args.file)
    origin = "Hugging Face"
    if sha is None:
        print("Hugging Face hides the sha256 of this gated repo; reading it from ModelScope")
        sha, ms_size = modelscope_lfs_info(modelscope, args.repo, args.file)
        if ms_size != size:
            sys.exit(f"ModelScope lists {ms_size} bytes but Hugging Face lists {size} bytes; not using it")
        origin = "ModelScope, size matches Hugging Face"
    print(f"{args.repo}/{args.file}: {size / MB:,.0f} MB, sha256 {sha} ({origin})")
    if dest.exists():
        if sha256_of(dest) == sha:
            print(f"already present and verified: {dest}")
            return
        sys.exit(f"{dest} exists but its sha256 does not match; delete it and run again")

    for name in [args.source] if args.source else SOURCES:
        opener, template = SOURCES[name]
        if name == "modelscope":
            opener = modelscope
        print(f"downloading from {name} ...")
        try:
            fetch(opener, template.format(repo=args.repo, file=urllib.parse.quote(args.file)), part, size)
            break
        except (OSError, ValueError) as e:
            print(f"\n  {name} failed: {e}")
    else:
        sys.exit("all sources failed; run again to resume from the .part file")

    print("verifying sha256 ...")
    if sha256_of(part) != sha:
        part.unlink()
        sys.exit("sha256 mismatch, the download was discarded")
    part.replace(dest)
    print(f"saved and verified: {dest}")


if __name__ == "__main__":
    main()
