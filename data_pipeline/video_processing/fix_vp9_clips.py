#!/usr/bin/env python3
"""
Re-encode VP9 game_arts clips to H264 + rebuild Gemma frame cache for them.

Reads the failed clip list from precache.log, locates each .mp4 under
data/gen_qa_v6/*/clips/, ffmpeg-transcodes to H264 in place (via .tmp.mp4),
then re-decodes 16 evenly-spaced frames with decord and writes the npz to
data/cache/gemma_frames/<clip_id>.npz.
"""
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path("/hpc2hdd/home/yfan546/workplace/audiovisual_bench")
PRECACHE_LOG = ROOT / "logs/videollama_eval/gemma/precache.log"
CACHE_DIR = ROOT / "data/cache/gemma_frames"
NUM_FRAMES = 16
CLIP_SEARCH_DIRS = [
    ROOT / "data/gen_qa_v6/game_arts/clips",
    ROOT / "data/gen_qa_v6/cinematic_arts/clips",
    ROOT / "data/gen_qa_v6/static_visual_arts/clips",
    ROOT / "data/gen_qa_v6/stage_performing_arts/clips",
]


def parse_failed_clip_ids():
    ids = set()
    pat = re.compile(r"\[fail\]\s+([^:]+):")
    if not PRECACHE_LOG.exists():
        print(f"missing {PRECACHE_LOG}", flush=True)
        return []
    with PRECACHE_LOG.open() as f:
        for line in f:
            m = pat.search(line)
            if m:
                ids.add(m.group(1).strip())
    return sorted(ids)


def find_clip_path(clip_id):
    name = f"{clip_id}.mp4"
    for d in CLIP_SEARCH_DIRS:
        p = d / name
        if p.exists():
            return p
    return None


def transcode_h264(src):
    tmp = src.with_suffix(".mp4.h264.tmp.mp4")
    if tmp.exists():
        tmp.unlink()
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(src),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "23",
        "-c:a", "aac", "-b:a", "128k", "-ac", "2",
        "-movflags", "+faststart",
        str(tmp),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if res.returncode != 0 or not tmp.exists() or tmp.stat().st_size < 1024:
        if tmp.exists():
            tmp.unlink()
        return False, (res.stderr or "")[:500]
    tmp.replace(src)
    return True, ""


def cache_frames(clip_id, mp4_path):
    import numpy as np
    from decord import VideoReader, cpu
    out = CACHE_DIR / f"{clip_id}.npz"
    if out.exists():
        return True, "already cached"
    vr = VideoReader(str(mp4_path), ctx=cpu(0), num_threads=1)
    n = len(vr)
    if n < 2:
        return False, f"too few frames {n}"
    idx = np.linspace(0, n - 1, NUM_FRAMES).round().astype(int).tolist()
    arr = vr.get_batch(idx).asnumpy().astype(np.uint8)
    np.savez_compressed(out, frames=arr)
    return True, f"{arr.shape}"


def process_one(clip_id):
    src = find_clip_path(clip_id)
    if src is None:
        return clip_id, False, "not found"
    ok, msg = transcode_h264(src)
    if not ok:
        return clip_id, False, f"ffmpeg: {msg}"
    ok, msg = cache_frames(clip_id, src)
    if not ok:
        return clip_id, False, f"decord: {msg}"
    return clip_id, True, msg


def main():
    ids = parse_failed_clip_ids()
    print(f"found {len(ids)} failed clip ids in precache.log", flush=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ok_count = 0
    fail_count = 0
    fails = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(process_one, cid): cid for cid in ids}
        for i, f in enumerate(as_completed(futs)):
            cid, ok, msg = f.result()
            tag = "ok" if ok else "FAIL"
            print(f"[{i+1}/{len(ids)}] {tag} {cid} {msg}", flush=True)
            if ok:
                ok_count += 1
            else:
                fail_count += 1
                fails.append((cid, msg))
    print(f"done in {time.time()-t0:.0f}s  ok={ok_count}  fail={fail_count}", flush=True)
    if fails:
        print("\nremaining failures:", flush=True)
        for cid, msg in fails:
            print(f"  {cid} :: {msg}", flush=True)


if __name__ == "__main__":
    main()
