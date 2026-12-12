"""Minimal ComfyUI API client: queue an SD1.5 text-to-image workflow and wait for the image.

Start ComfyUI first (run_comfyui.bat), then from E:\\code\\othercode\\comfyui_study:

    .venv\\Scripts\\python.exe api_demo.py "a red fox in an autumn forest, golden hour"
    .venv\\Scripts\\python.exe api_demo.py "a lighthouse at dusk" --seed 42 --steps 25

WORKFLOW below is the "API format" of ComfyUI's default graph: nodes keyed by id, where
each input is either a literal value or a link [source_node_id, output_index].
In the web UI you can export any graph in this format via Workflow -> Export (API).
"""
import argparse
import json
import random
import sys
import time
import urllib.error
import urllib.request

SERVER = "http://127.0.0.1:8188"
# Talk to the local server directly, never through HTTP(S)_PROXY.
_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

WORKFLOW = {
    # Loads the UNet (output 0), the CLIP text encoder (1) and the VAE (2) from one file.
    "4": {"class_type": "CheckpointLoaderSimple",
          "inputs": {"ckpt_name": "v1-5-pruned-emaonly-fp16.safetensors"}},
    # Positive prompt -> conditioning.
    "6": {"class_type": "CLIPTextEncode",
          "inputs": {"clip": ["4", 1], "text": ""}},
    # Negative prompt -> conditioning.
    "7": {"class_type": "CLIPTextEncode",
          "inputs": {"clip": ["4", 1], "text": "blurry, low quality, watermark, text"}},
    # Empty latent: 512x512 pixels -> 64x64 latent.
    "5": {"class_type": "EmptyLatentImage",
          "inputs": {"width": 512, "height": 512, "batch_size": 1}},
    # The denoising loop.
    "3": {"class_type": "KSampler",
          "inputs": {"model": ["4", 0], "positive": ["6", 0], "negative": ["7", 0],
                     "latent_image": ["5", 0], "seed": 0, "steps": 20, "cfg": 7.0,
                     "sampler_name": "euler", "scheduler": "normal", "denoise": 1.0}},
    # Latent -> pixels.
    "8": {"class_type": "VAEDecode",
          "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
    # Writes PNGs (with the workflow embedded) to ComfyUI/output.
    "9": {"class_type": "SaveImage",
          "inputs": {"images": ["8", 0], "filename_prefix": "api_demo"}},
}


def call(path, payload=None, timeout=10):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(SERVER + path, data=data,
                                 headers={"Content-Type": "application/json"})
    with _opener.open(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def wait_for_server(limit_s=300):
    deadline = time.time() + limit_s
    while True:
        try:
            return call("/system_stats")
        except OSError:
            if time.time() > deadline:
                sys.exit(f"ComfyUI did not answer at {SERVER} within {limit_s}s - is it running?")
            time.sleep(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt", nargs="?",
                    default="a red fox sitting in an autumn forest, golden hour, highly detailed photo")
    ap.add_argument("--seed", type=int, help="random if omitted")
    ap.add_argument("--steps", type=int, default=20)
    args = ap.parse_args()

    stats = wait_for_server()
    sysinfo, dev = stats.get("system", {}), (stats.get("devices") or [{}])[0]
    print(f"ComfyUI {sysinfo.get('comfyui_version', '?')} | torch {sysinfo.get('pytorch_version', '?')}"
          f" | {dev.get('name', '?')}")

    wf = json.loads(json.dumps(WORKFLOW))  # deep copy
    seed = args.seed if args.seed is not None else random.randrange(2**32)
    wf["6"]["inputs"]["text"] = args.prompt
    wf["3"]["inputs"]["seed"] = seed
    wf["3"]["inputs"]["steps"] = args.steps

    t0 = time.time()
    try:
        prompt_id = call("/prompt", {"prompt": wf})["prompt_id"]
    except urllib.error.HTTPError as e:
        sys.exit("ComfyUI rejected the workflow:\n" + e.read().decode("utf-8", "replace"))
    print(f"queued {prompt_id} (seed {seed}, {args.steps} steps)")

    while True:
        entry = call(f"/history/{prompt_id}").get(prompt_id)
        status = (entry or {}).get("status", {})
        if status.get("status_str") == "error":
            sys.exit("generation failed:\n" + json.dumps(status.get("messages"), indent=2))
        if status.get("completed"):
            break
        if time.time() - t0 > 900:
            sys.exit("timed out waiting for the result")
        time.sleep(0.25)

    for node_out in entry["outputs"].values():
        for img in node_out.get("images", []):
            sub = img.get("subfolder") or ""
            print(f"saved: ComfyUI/output/{sub + '/' if sub else ''}{img['filename']}")
    print(f"done in {time.time() - t0:.1f}s (queue -> image saved)")


if __name__ == "__main__":
    main()
