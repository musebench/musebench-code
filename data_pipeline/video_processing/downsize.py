#!/usr/bin/env python3
"""Downsize frames in-place to 224px height, JPEG q70. Reduces 2.5GB -> ~500MB."""
import os, subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = "/hpc2hdd/home/yfan546/workplace/audiovisual_bench/data/gen_qa_v3/refine_frames"

def process(path):
    try:
        subprocess.run(["ffmpeg","-y","-hide_banner","-loglevel","error",
                        "-i",path,"-vf","scale=-2:224","-q:v","4",path+".tmp.jpg"],
                       check=True, timeout=30)
        os.replace(path+".tmp.jpg", path)
        return "ok"
    except Exception as e:
        return f"err:{e}"

def main():
    files = []
    for d in os.listdir(ROOT):
        sub = os.path.join(ROOT, d)
        if os.path.isdir(sub):
            for f in os.listdir(sub):
                if f.endswith(".jpg"):
                    files.append(os.path.join(sub, f))
    print(f"Total: {len(files)}", flush=True)
    ok=err=0
    with ProcessPoolExecutor(max_workers=32) as ex:
        futs = [ex.submit(process, p) for p in files]
        for i, fut in enumerate(as_completed(futs)):
            r = fut.result()
            if r == "ok": ok += 1
            else: err += 1
            if (i+1) % 2000 == 0:
                print(f"[{i+1}/{len(files)}] ok={ok} err={err}", flush=True)
    print(f"DONE ok={ok} err={err}", flush=True)

if __name__ == "__main__":
    main()
