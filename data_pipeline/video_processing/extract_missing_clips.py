#!/usr/bin/env python3
"""Extract the 439 legacy game_arts clips into mp4 files using ffmpeg.

Writes to ~/workplace/audiovisual_bench/data/gen_qa_v6/game_arts/clips/<source_clip_id>.mp4
Resumable: skips outputs already present and >0 bytes.
Manifest jsonl appended per-item to a shared NFS location for cross-host monitoring.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path("/hpc2hdd/home/yfan546/workplace/audiovisual_bench")
SOURCE_ROOTS = [
    PROJECT / "data" / "crawl_v6" / "youtube_videos",
    PROJECT / "data" / "crawl_v6" / "bilibili_videos",
]
OUT_DIR = PROJECT / "data" / "gen_qa_v6" / "game_arts" / "clips"
MANIFEST = PROJECT / "data" / "gen_qa_v6" / "game_arts" / "extract_missing_manifest.jsonl"


def find_source(category: str, source_video: str) -> Path | None:
    for root in SOURCE_ROOTS:
        for ext in (".mp4", ".mkv", ".webm", ".mov"):
            p = root / category / f"{source_video}{ext}"
            if p.is_file():
                return p
    return None


def extract(src: Path, start: float, end: float, dst: Path) -> tuple[bool, str]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    duration = max(end - start, 0.5)
    # Use re-encode for accurate seek (legacy clips often need exact times for QA correctness)
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-ss", f"{start:.3f}",
        "-i", str(src),
        "-t", f"{duration:.3f}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart",
        str(dst),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=600)
        if dst.exists() and dst.stat().st_size > 1000:
            return True, "ok"
        return False, "empty_output"
    except subprocess.CalledProcessError as e:
        return False, f"ffmpeg_error: {e.stderr.decode('utf-8', 'replace')[:300]}"
    except subprocess.TimeoutExpired:
        return False, "timeout"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--items-json", type=Path, required=True, help="Subset of 439 items to process on this host (chunk file).")
    p.add_argument("--host-tag", required=True, help="Host identifier for manifest entries.")
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    items = json.load(open(args.items_json))
    if args.limit > 0:
        items = items[: args.limit]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)

    # Dedupe by source_clip_id (different questions can share a clip)
    seen = {}
    for it in items:
        sid = it.get("source_clip_id")
        if sid and sid not in seen:
            seen[sid] = it
    pending_keys = sorted(seen.keys())
    print(f"[load] host={args.host_tag} unique_clips={len(pending_keys)}", flush=True)

    fout = open(MANIFEST, "a", buffering=1)
    started = time.time()
    n_ok = 0; n_skip = 0; n_fail = 0
    for i, sid in enumerate(pending_keys, 1):
        it = seen[sid]
        out = OUT_DIR / f"{sid}.mp4"
        rec = {
            "host": args.host_tag,
            "source_clip_id": sid,
            "category": it.get("category"),
            "start": it.get("start_time"),
            "end": it.get("end_time"),
            "duration": it.get("duration"),
            "source_video": it.get("source_video"),
        }
        if out.exists() and out.stat().st_size > 1000:
            rec["status"] = "skip_existing"
            rec["out_path"] = str(out)
            rec["size"] = out.stat().st_size
            n_skip += 1
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            continue
        src = find_source(it.get("category"), it.get("source_video"))
        if src is None:
            rec["status"] = "no_source"
            n_fail += 1
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            continue
        ok, msg = extract(src, float(it.get("start_time")), float(it.get("end_time")), out)
        if ok:
            rec["status"] = "ok"
            rec["out_path"] = str(out)
            rec["size"] = out.stat().st_size
            n_ok += 1
        else:
            rec["status"] = "fail"
            rec["error"] = msg
            n_fail += 1
        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if i % 5 == 0 or i == len(pending_keys):
            elapsed = time.time() - started
            rate = i / max(elapsed, 1e-3)
            eta_min = (len(pending_keys) - i) / max(rate, 1e-6) / 60
            print(f"[{args.host_tag}] {i}/{len(pending_keys)} ok={n_ok} skip={n_skip} fail={n_fail} rate={rate:.2f}/s eta={eta_min:.1f}min", flush=True)
    fout.close()
    print(f"[{args.host_tag}] DONE elapsed_min={(time.time() - started) / 60:.1f}", flush=True)


if __name__ == "__main__":
    main()
