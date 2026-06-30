#!/usr/bin/env python3
"""
Fix QA items that have empty relevant_clips / supporting_transcript.

For each affected video:
1. Delete stale _qa_matched.json, _qa_final.json, _qa.json
2. Re-run Phase C match + Phase D distract + Phase E extract

Usage:
    python -m scripts.fix_empty_clips [--dry-run]
"""
import argparse
import json
import glob
import os
import sys

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Only list, don't delete")
    args = parser.parse_args()

    fix_list_path = "logs/0407_keye_long/fix_empty_clips.json"
    fix_list = json.load(open(fix_list_path))

    deleted = 0
    for item in fix_list:
        vid_dir = item["vid_dir"]
        vid_id = os.path.basename(vid_dir)
        cat = item["category"]

        # Files to delete so pipeline re-generates them
        stale_files = [
            os.path.join(vid_dir, f"{vid_id}_qa_matched.json"),
            os.path.join(vid_dir, f"{vid_id}_qa_final.json"),
            os.path.join(vid_dir, f"{vid_id}_qa.json"),
        ]

        for f in stale_files:
            if os.path.exists(f):
                if args.dry_run:
                    print(f"  [dry-run] would delete: {f}")
                else:
                    os.remove(f)
                    deleted += 1

    print(f"{'[dry-run] ' if args.dry_run else ''}Deleted {deleted} stale files for {len(fix_list)} videos")
    if not args.dry_run:
        print("Now re-run pipeline with --phase generate,distract,extract --skip-existing")


if __name__ == "__main__":
    main()
