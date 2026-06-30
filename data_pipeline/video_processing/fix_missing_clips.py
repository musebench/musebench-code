#!/usr/bin/env python3
"""Fix missing clips for MuseBench V2 benchmark.

Strategy:
  1. _vXX clips where base clip exists -> symlink
  2. Clips with source_video + start/end time -> ffmpeg extract
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path("/hpc2hdd/home/yfan546/workplace/audiovisual_bench")
BM = ROOT / "data" / "gen_qa_v6" / "benchmark_v2_full.json"
CLIP_VERSIONS = ["gen_qa_v6", "gen_qa_v5", "gen_qa_v4", "gen_qa_v3"]
SOURCE_VIDEO_ROOTS = [
    ROOT / "data" / "crawl_v6" / "youtube_videos",
    ROOT / "data" / "crawl_v6" / "bilibili_videos",
    ROOT / "data" / "video" / "youtube",
    ROOT / "data" / "video" / "bilibili",
]
OUTPUT_DIR = ROOT / "data" / "gen_qa_v6"


def find_clip(cf, cat):
    for ver in CLIP_VERSIONS:
        base = ROOT / "data" / ver
        for p in [base / cf, base / "clips" / cf,
                  base / cat / cf, base / cat / "clips" / cf]:
            if p.is_file():
                return p
    return None


def find_source_video(source_video, category):
    if not source_video:
        return None
    for root in SOURCE_VIDEO_ROOTS:
        for suffix in (".mp4", ".mkv", ".webm", ".mov"):
            candidate = root / category / f"{source_video}{suffix}"
            if candidate.is_file():
                return candidate
    return None


def extract_clip(source_path, start, end, output_path):
    duration = end - start
    cmd = [
        "ffmpeg", "-v", "error",
        "-ss", f"{start:.3f}",
        "-i", str(source_path),
        "-t", f"{duration:.3f}",
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-c:a", "aac", "-b:a", "128k",
        "-y", str(output_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True, timeout=120)


def main():
    dry_run = "--dry-run" in sys.argv

    data = json.load(open(BM))
    print(f"Loaded {len(data)} items")

    symlinked = 0
    extracted = 0
    failed = 0

    for item in data:
        cf = item.get("clip_file", "")
        cat = item.get("category", "")
        if not cf:
            continue

        if find_clip(cf, cat):
            continue

        target_path = OUTPUT_DIR / cat / cf
        target_path.parent.mkdir(parents=True, exist_ok=True)

        if target_path.exists():
            continue

        is_vxx = bool(re.search(r"_v\d+", cf))
        if is_vxx:
            base_cf = re.sub(r"_v\d+\.mp4", ".mp4", cf)
            base_path = find_clip(base_cf, cat)
            if base_path:
                if dry_run:
                    print(f"  [DRY] symlink {target_path} -> {base_path}")
                else:
                    try:
                        os.symlink(str(base_path), str(target_path))
                        symlinked += 1
                    except OSError as e:
                        print(f"  FAIL symlink {cf}: {e}")
                        failed += 1
                continue

        sv = item.get("source_video", "")
        st = item.get("start_time")
        et = item.get("end_time")
        if sv and st is not None and et is not None:
            source_path = find_source_video(sv, cat)
            if source_path:
                if dry_run:
                    print(f"  [DRY] extract {cf} from {source_path} [{st}-{et}]")
                else:
                    try:
                        extract_clip(source_path, st, et, target_path)
                        extracted += 1
                        if extracted % 20 == 0:
                            print(f"  extracted {extracted}...", flush=True)
                    except Exception as e:
                        print(f"  FAIL extract {cf}: {e}")
                        failed += 1
                continue

        print(f"  UNRESOLVABLE: {cf}")
        failed += 1

    print(f"\nDone. symlinked={symlinked} extracted={extracted} failed={failed}")


if __name__ == "__main__":
    main()
