"""命令行换装：给照片、要换的衣物和新衣服的描述，用 --model 选模型。

在 app 目录下运行：
  python swap.py --list                                                   列出能选的模型，以及各自还缺哪些文件
  python swap.py 照片.jpg --target t-shirt --prompt "a red and black plaid flannel shirt"
  python swap.py 照片.jpg --model klein --target t-shirt --prompt "a navy long-sleeve shirt"
  python swap.py 照片目录 --model fill-dev --target jacket --prompt "a beige trench coat" --out 结果目录
  python swap.py 照片.jpg --model all --seed 1 --target skirt --prompt "a red tartan pleated skirt"
                                                                          同一张图、同一个种子，每个模型各换一遍
  python swap.py 照片.jpg --target jeans --mask-only                       只看识别出的蒙版，调参用

模型在 models.json 里登记，不写 --model 时用里面的 default。ComfyUI 没在运行时会自动在后台启动，跑完自动关闭。
--target 用英文；--prompt 用英文效果最好（指令编辑类模型也能看懂中文）。
"""
import argparse
import json
import random
import sys
from pathlib import Path

import client
import pipeline
from client import SwapError

KIND_NAMES = {"fill": "局部重绘", "edit": "指令编辑"}


def collect_images(paths):
    found = []
    for p in map(Path, paths):
        if p.is_dir():
            found += sorted(f for f in p.iterdir() if f.suffix.lower() in pipeline.IMAGE_EXTS)
        elif p.is_file():
            found.append(p)
        else:
            raise SwapError(f"找不到 {p}")
    return found


def list_models(models, default, files):
    up, listing = client.server_up(), {}
    for m in models.values():
        state = "ComfyUI 没在运行，没检查文件"
        if up:
            missing = pipeline.missing_files(m, listing)
            state = f"缺 {len(missing)} 个文件，运行 python download.py {m['id']}" if missing else "可用"
        print(f"{m['id']}{'（默认）' if m['id'] == default else ''}  {m['name']}  {KIND_NAMES[m['kind']]}  {state}")
        print(f"    {m['about']}")
        for folder, name in pipeline.needed_files(m):
            print(f"    {folder}\\{name}  {files.get(name, {}).get('size', '')}")


def main():
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="*", help="图片文件或文件夹")
    ap.add_argument("--model", help="models.json 里的模型 id；多个用逗号分隔，all 表示全部可用的模型")
    ap.add_argument("--list", action="store_true", help="列出模型")
    ap.add_argument("--target", default="clothes",
                    help="要换掉的衣物（英文）：shirt / t-shirt / jacket / dress / jeans ...；多个用逗号分隔，"
                         "如 't-shirt, jeans'（一次换几件）")
    ap.add_argument("--prompt", default="", help="新衣服的描述，如 'a red plaid flannel shirt'")
    ap.add_argument("--out", help="结果保存目录，默认 outputs\\cli")
    ap.add_argument("--seed", type=int, help="不填则每张图随机")
    ap.add_argument("--steps", type=int, help="采样步数，默认用 models.json 里的值")
    ap.add_argument("--guidance", type=float, help="引导强度（局部重绘类模型），默认用 models.json 里的值")
    ap.add_argument("--refine", type=float, help="细节修复强度（局部重绘类模型），0 表示跳过")
    ap.add_argument("--megapixels", type=float, default=1.0, help="工作分辨率（百万像素）")
    ap.add_argument("--threshold", type=float, default=0.5, help="SAM3 识别阈值，识别不到时调低")
    ap.add_argument("--grow", type=int, default=16, help="蒙版外扩像素，新衣服比旧衣服宽大时调大")
    ap.add_argument("--feather", type=int, default=24, choices=range(1, 32), metavar="1-31", help="羽化半径")
    ap.add_argument("--no-paste", action="store_true", help="指令编辑类模型：不贴回原图，直接输出整张重新生成的图")
    ap.add_argument("--mask-only", action="store_true", help="只输出识别出的蒙版，用来调 --target / --threshold")
    ap.add_argument("--export-workflow", metavar="PATH", help="把工作流导出成 PATH_模型id.json（API 格式，可以拖进 ComfyUI）")
    a = ap.parse_args()
    if not (a.inputs or a.list):
        ap.error("请给出图片或文件夹（或者用 --list 看有哪些模型）")

    proc = None
    try:
        client.load_config()
        models, default, files = pipeline.load_models()
        if a.list:
            return list_models(models, default, files)
        o = pipeline.Options(target=a.target, prompt=a.prompt, mask_only=a.mask_only, threshold=a.threshold,
                             grow=a.grow, feather=a.feather, megapixels=a.megapixels, steps=a.steps,
                             guidance=a.guidance, refine=a.refine, paste_back=not a.no_paste)
        ids = list(models) if a.model == "all" else [i.strip() for i in (a.model or default).split(",") if i.strip()]
        chosen = [pipeline.get_model(models, i) for i in ids]
        for model in chosen:
            pipeline.check_request(model, o)
        images = collect_images(a.inputs)
        out_dir = Path(a.out) if a.out else client.OUTPUTS / "cli"
        out_dir.mkdir(parents=True, exist_ok=True)

        proc = client.ensure_server()
        if a.model == "all":  # 缺文件的模型跳过，其余照跑
            listing = {}
            skipped = [m for m in chosen if pipeline.missing_files(m, listing)]
            for m in skipped:
                print(f"跳过 {m['id']}：缺模型文件（python download.py {m['id']}）")
            chosen = [m for m in chosen if m not in skipped]
            if not chosen:
                raise SwapError("没有可用的模型")
        for model in chosen:
            pipeline.check_model(model, files)
        if a.mask_only:
            chosen = chosen[:1]  # 识别用的都是 SAM3，和选哪个模型无关

        def report_mask(out):
            if out["coverage"] == 0:
                print(f"    没有识别到 '{a.target}'，跳过。换个说法（shirt / t-shirt / jacket / clothes）或调低 --threshold")
            else:
                print(f"    蒙版覆盖画面 {out['coverage']:.1%}：{out['mask']}", flush=True)

        for i, path in enumerate(images, 1):
            seed = a.seed if a.seed is not None else random.randrange(2**32)
            for model in chosen:
                print(f"[{i}/{len(images)}] {path.name}  模型={model['id']}  target={a.target!r}  seed={seed}", flush=True)
                if a.export_workflow and i == 1 and not a.mask_only:
                    dest = Path(f"{a.export_workflow}_{model['id']}.json")
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    nodes = pipeline.build_nodes(client.upload_image(path), model, o, seed)
                    dest.write_text(json.dumps(nodes, ensure_ascii=False, indent=1), encoding="utf-8")
                    print(f"    已导出工作流：{dest}")
                out = pipeline.swap_one(path, model, o, seed, out_dir, on_mask=report_mask)
                for key in ("result", "compare"):
                    if out[key]:
                        print(f"    已保存：{out[key]}")
    except SwapError as e:
        sys.exit(str(e))
    except OSError as e:
        sys.exit(f"和 ComfyUI（{client.CONFIG['comfy_url']}）通信出错：{e}")
    finally:
        if proc:
            client.stop_server(proc)


if __name__ == "__main__":
    main()
