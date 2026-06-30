#!/usr/bin/env python3
"""Extract 4 uniformly-sampled frames per item. Run on server."""
import json, os, subprocess, sys
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = "/hpc2hdd/home/yfan546/workplace/audiovisual_bench"
BENCH = f"{ROOT}/data/gen_qa_v3/benchmark_v3_hard_v3.json"
OUT_DIR = f"{ROOT}/data/gen_qa_v3/refine_frames"
os.makedirs(OUT_DIR, exist_ok=True)

def extract(item):
    iid = item["id"]
    cat = item["category"]
    clip = f"{ROOT}/data/gen_qa_v3/{cat}/clips/{item['clip_file']}"
    out_sub = f"{OUT_DIR}/{iid}"
    if os.path.isdir(out_sub) and len(os.listdir(out_sub)) >= 4:
        return iid, "skip"
    os.makedirs(out_sub, exist_ok=True)
    if not os.path.exists(clip):
        return iid, "no_clip"
    dur = max(float(item.get("duration", 0)) or 0.001, 0.001)
    # 4 frames -> fps = 4/dur
    fps = 4.0 / dur
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
           "-i", clip, "-vf", f"fps={fps},scale=-2:384",
           "-frames:v", "4", f"{out_sub}/f_%02d.jpg"]
    try:
        subprocess.run(cmd, check=True, timeout=60, stderr=subprocess.PIPE)
        return iid, "ok"
    except Exception as e:
        return iid, f"err:{type(e).__name__}"

def main():
    with open(BENCH) as f:
        d = json.load(f)
    items = d["items"]
    print(f"Total: {len(items)}", flush=True)
    done = skipped = errs = 0
    with ProcessPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(extract, it) for it in items]
        for i, fut in enumerate(as_completed(futs)):
            iid, status = fut.result()
            if status == "ok": done += 1
            elif status == "skip": skipped += 1
            else: errs += 1
            if (i+1) % 200 == 0:
                print(f"[{i+1}/{len(items)}] ok={done} skip={skipped} err={errs}", flush=True)
    print(f"DONE ok={done} skip={skipped} err={errs}", flush=True)

if __name__ == "__main__":
    main()
