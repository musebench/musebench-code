#!/usr/bin/env python3
"""
Merge per-segment clips into one video per source video.

Before: data/gen_qa_v3/{cat}/clips/cin_a3f8b2e1_00.mp4, _01.mp4, _02.mp4
After:  data/gen_qa_v3/{cat}/clips/cin_a3f8b2e1.mp4  (all segments concatenated)

Segments are sorted by start_time and concatenated with ffmpeg concat demuxer.
Individual segment clips are removed after successful merge.

Usage:
  python scripts/merge_v3_clips.py
  python scripts/merge_v3_clips.py --category cinematic_arts --dry-run
"""
import argparse
import collections
import json
import os
import subprocess
import sys
import tempfile

CATEGORIES = ["cinematic_arts", "static_visual_arts", "stage_performing_arts", "game_arts"]
BASE_DIR = "data/gen_qa_v3"


def collect_groups(category: str) -> dict:
    """
    Group QA items by source video (same hash prefix).
    Returns {video_key: [(qa_id, start_time, clip_path, qa_json_path), ...]}
    """
    qa_dir = os.path.join(BASE_DIR, category, "qa")
    if not os.path.isdir(qa_dir):
        return {}

    groups = collections.defaultdict(list)
    for fname in os.listdir(qa_dir):
        if not fname.endswith(".json"):
            continue
        qa_id = fname.replace(".json", "")
        # ID: cin_a3f8b2e1_02 -> video_key = cin_a3f8b2e1
        parts = qa_id.rsplit("_", 1)
        if len(parts) != 2:
            continue
        video_key = parts[0]

        qa_path = os.path.join(qa_dir, fname)
        try:
            with open(qa_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            continue

        start_time = data.get("start_time", 0)
        clip_name = data.get("clip_file", "")
        clip_path = os.path.join(BASE_DIR, category, "clips", clip_name)

        groups[video_key].append((qa_id, start_time, clip_path, qa_path))

    return groups


def merge_clips(video_key: str, items: list, category: str, dry_run: bool = False) -> bool:
    """
    Merge segment clips into one video.
    Returns True on success.
    """
    # Sort by start_time
    items.sort(key=lambda x: x[1])

    # Check which clips exist
    existing = [(qa_id, st, cp, qp) for qa_id, st, cp, qp in items if os.path.isfile(cp)]
    if not existing:
        return False

    if len(existing) == 1:
        # Single clip — just rename
        qa_id, st, cp, qp = existing[0]
        merged_path = os.path.join(BASE_DIR, category, "clips", f"{video_key}.mp4")
        if os.path.exists(merged_path):
            return True
        if dry_run:
            print(f"  [dry-run] rename {os.path.basename(cp)} -> {video_key}.mp4")
            return True
        os.rename(cp, merged_path)
        # Update QA JSON
        _update_qa_clip(qp, f"{video_key}.mp4")
        return True

    merged_path = os.path.join(BASE_DIR, category, "clips", f"{video_key}.mp4")
    if os.path.exists(merged_path):
        # Already merged — just clean up individual clips and update JSONs
        for qa_id, st, cp, qp in existing:
            if os.path.isfile(cp) and cp != merged_path:
                os.unlink(cp)
            _update_qa_clip(qp, f"{video_key}.mp4")
        return True

    if dry_run:
        print(f"  [dry-run] merge {len(existing)} clips -> {video_key}.mp4")
        return True

    # Create concat list file
    try:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            concat_file = f.name
            for _, _, cp, _ in existing:
                # ffmpeg concat requires absolute paths
                abs_cp = os.path.abspath(cp)
                escaped = abs_cp.replace("'", "'\\''")
                f.write(f"file '{escaped}'\n")

        # Run ffmpeg concat (re-encode to ensure compatibility)
        subprocess.run(
            [
                "ffmpeg", "-v", "quiet", "-y",
                "-f", "concat", "-safe", "0",
                "-i", concat_file,
                "-c:v", "libx264", "-c:a", "aac",
                merged_path,
            ],
            check=True, timeout=600,
        )

        # Verify output
        if not os.path.isfile(merged_path) or os.path.getsize(merged_path) == 0:
            print(f"  [ERROR] merge failed for {video_key}")
            return False

        # Remove individual clips
        for _, _, cp, _ in existing:
            if os.path.isfile(cp) and cp != merged_path:
                os.unlink(cp)

        # Update all QA JSONs to point to merged clip
        for _, _, _, qp in items:
            _update_qa_clip(qp, f"{video_key}.mp4")

        return True

    except Exception as e:
        print(f"  [ERROR] {video_key}: {e}")
        return False
    finally:
        if os.path.exists(concat_file):
            os.unlink(concat_file)


def _update_qa_clip(qa_path: str, new_clip_file: str):
    """Update clip_file field in QA JSON."""
    try:
        with open(qa_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        data["clip_file"] = new_clip_file
        with open(qa_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def main():
    parser = argparse.ArgumentParser(description="Merge V3 segment clips per source video")
    parser.add_argument("--category", default="", help="Single category (default: all)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    cats = [args.category] if args.category else CATEGORIES

    for cat in cats:
        print(f"\n=== {cat} ===")
        groups = collect_groups(cat)
        print(f"  {len(groups)} source videos")

        merged = 0
        skipped = 0
        failed = 0

        for video_key, items in sorted(groups.items()):
            if len(items) <= 0:
                continue
            ok = merge_clips(video_key, items, cat, args.dry_run)
            if ok:
                merged += 1
            else:
                failed += 1

            if (merged + failed) % 100 == 0:
                print(f"  progress: {merged} merged, {failed} failed / {len(groups)}")

        print(f"  Done: {merged} merged, {failed} failed")


if __name__ == "__main__":
    main()
