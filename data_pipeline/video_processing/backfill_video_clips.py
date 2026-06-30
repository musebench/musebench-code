#!/usr/bin/env python3
"""Backfill the video_clip field into QA JSON files for existing MP4 clips"""

import json
import os

from src.project_paths import QA_OUTPUT_ROOT


root = str(QA_OUTPUT_ROOT)
updated_files = 0
updated_fields = 0

for dp, _, fns in os.walk(root):
    for fn in fns:
        if fn.startswith("._") or not fn.endswith("_qa.json"):
            continue
        p = os.path.join(dp, fn)
        try:
            d = json.load(open(p, "r", encoding="utf-8"))
        except Exception:
            continue

        vid = d.get("video_id", "")
        changed = False

        for qi, q in enumerate(d.get("questions", [])):
            clip_path = os.path.join(dp, f"{vid}_q{qi}.mp4")
            if os.path.exists(clip_path):
                rel = os.path.relpath(clip_path, root)
                if q.get("video_clip") != rel:
                    q["video_clip"] = rel
                    changed = True
                    updated_fields += 1

        if changed:
            with open(p, "w", encoding="utf-8") as f:
                json.dump(d, f, ensure_ascii=False, indent=2)
            updated_files += 1
            n_clips = sum(1 for q in d["questions"] if q.get("video_clip"))
            print(f"  Updated: {p} ({n_clips} clips)")

print(f"\nTotal: {updated_files} files updated, {updated_fields} video_clip fields set")
