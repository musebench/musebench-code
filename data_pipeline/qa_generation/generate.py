#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
QA Benchmark Main entry for the generation pipeline

Five-stage pipeline:
  A. Video segmentation and frame extraction (segment)
  B. Generate clip-level visual descriptions (describe)
  C. QA generation — correct answers first (generate)
  D. Distractor generation (distract)
  E. Video clip extraction (extract)

Each stage has its own intermediate result cache (JSON) and supports --skip-existing for resuming.

Usage examples:
  # Full pipeline
  python -m src.qa --category cinematic_arts --phase all

  # Generate only visual descriptions
  python -m src.qa --category cinematic_arts --phase describe

  # Generate only QA (assumes descriptions are complete)
  python -m src.qa --category cinematic_arts --phase generate

  # Specify video directory (when videos are available)
  python -m src.qa --category cinematic_arts --video-dir /path/to/videos --phase all

  # Launcher
  ./run_qa_pipeline.sh --category cinematic_arts --phase all
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import cycle
from threading import Semaphore, Lock
from datetime import datetime, timezone
from pathlib import Path

from src.project_paths import DATA_ROOT, QA_OUTPUT_ROOT, TRANSCRIPTS_ROOT

# Project module
from .llm_client import QALLMClient, create_client, ContentFilterError
from .config import (
    QA_CATEGORY_CONFIGS,
    build_clip_description_prompt,
    build_qa_generation_prompt,
    build_clip_matching_prompt,
    build_distractor_prompt,
    get_all_categories,
    get_sub_domains,
)
from .clip_processor import (
    segment_video,
    extract_clip_frames,
    merge_clips,
    split_transcript_to_clips,
    summarize_clip_spans,
    get_video_duration,
)
from .keye_client import (
    KeyeClient,
    DEFAULT_KEYE_MODEL_DIR,
    DEFAULT_KEYE_SITE_PACKAGES,
)


# ==============================================================================
# Default paths
# ==============================================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent  # Project root directory
DEFAULT_TRANSCRIPT_DIR = str(TRANSCRIPTS_ROOT)
DEFAULT_VIDEO_DIR = str(DATA_ROOT)
DEFAULT_OUTPUT_DIR = str(QA_OUTPUT_ROOT)


# ==============================================================================
# Category inference
# ==============================================================================

# Category keyword mapping (sorted by priority + specificity)
# Rule: match more specific keywords first (e.g."cinematography"），Avoid vague terms (e.g."art"）False matches
CATEGORY_TITLE_RULES: list[tuple[str, list[str]]] = [
    ("cinematic_arts", [
        "Film", "Shot analysis", "Cinematography", "cinematography", "film analysis", "film essay",
        "every frame", "shot composition", "Editing techniques", "Montage", "montage",
        "Blocking", "mise-en-scène", "mise en scene", "movie breakdown",
        "film technique", "camera angle", "camera movement", "color grading",
        "sound design in film", "film editing", "video essay film",
        "Film解说", "Film分析", "Film技法", "Cinematography techniques", "Directing techniques",
    ]),
    ("game_arts", [
        "Games", "game design", "game art", "level design", "game visual",
        "video game", "game dev", "game aesthetic", "pixel art", "roguelike",
        "rendering", "Rendering", "CGAnimation", "game engine", "unreal", "unity",
        "Level design", "Environmental storytelling", "cel shading", "ray tracing",
    ]),
    ("stage_performing_arts", [
        "Drama", "Stage", "Opera", "Musical", "musical theatre", "musical theater",
        "stage design", "stage lighting", "theatrical", "theatre", "theater",
        "opera", "broadway", "west end", "Acting training", "Acting workshop",
        "Stanislavski", "stanislavski", "brecht", "Brecht",
        "stand-up", "standup", "comedy special", "vaudeville",
        "takarazuka", "Takarazuka", "dramaturgy", "blocking",
        "performing arts", "performance art", "meisner",
        "curtain call", "sondheim", "sweeney todd", "les misérables",
        "Les Misérables", "Cats musical", "phantom of the opera",
    ]),
    ("static_visual_arts", [
        "Painting", "Photographs", "photography analysis", "photography technique",
        "painting analysis", "fine art", "art history", "art analysis",
        "Composition rules", "Composition techniques", "Color theory", "color theory",
        "impressionism", "impressionist", "Pointillism", "chiaroscuro",
        "Light-dark contrast", "golden ratio", "Golden ratio", "Oil painting", "Watercolor",
        "sculpture", "Sculpture", "Fine art history", "Art history",
        "national geographic photo", "Master photographers", "Lighting temperature",
    ]),
]


def infer_category_from_title(video_id: str) -> str | None:
    """
    Infer category from video title (video_id)

    Returns:
        Matched category name; return None if unable to infer
    """
    title_lower = video_id.lower()

    for cat, keywords in CATEGORY_TITLE_RULES:
        for kw in keywords:
            if kw.lower() in title_lower:
                return cat

    return None


def infer_category_with_llm(
    video_id: str,
    transcript_excerpt: str,
    client: QALLMClient,
) -> str:
    """
    Use LLM to infer video category

    Args:
        video_id: Video title/ID
        transcript_excerpt: First 500 characters of transcript
        client: LLM Client

    Returns:
        Inferred category name
    """
    system_prompt = """You are an audiovisual-arts classifier. Based on the video title and transcript excerpt, assign the video to exactly one of these categories:

1. cinematic_arts — film analysis, shot language, editing, mise-en-scène, sound design
2. static_visual_arts — painting analysis, photography technique, art history, composition and color theory
3. stage_performing_arts — theatre, opera, musical theatre, stage design, theatrical lighting, performance training
4. game_arts — game art/design, CG animation, rendering, level visual design

Output exactly one JSON object: {"category": "xxx"}
If uncertain, return the most likely category."""

    user_prompt = f"Video title: {video_id}\n\nTranscript excerpt (first 500 chars):\n{transcript_excerpt[:500]}"

    try:
        result = client.call_text_json(system_prompt, user_prompt)
        cat = result.get("category", "")
        if cat in get_all_categories():
            return cat
    except Exception:
        pass

    return "cinematic_arts"  # Default fallback


# ==============================================================================
# Utility functions
# ==============================================================================

def load_transcripts(
    transcript_dir: str,
    category: str | None = None,
    max_videos: int = 0,
    client: QALLMClient | None = None,
    min_text_length: int = 2000,
    video_list: list[str] | None = None,
) -> list[dict]:
    """
    Load transcript files and infer category based on title/LLM

    Args:
        transcript_dir: Transcripts directory
        category: Filter category (None = All)
        max_videos: Maximum number to load (0 = All)
        client: LLM Client (used to infer unknown categories, optional)
        min_text_length: Minimum transcript text length

    Returns:
        List of transcript records
    """
    pattern = os.path.join(transcript_dir, "*.json")
    files = sorted(glob.glob(pattern))

    transcripts = []
    infer_stats = {"title": 0, "llm": 0, "original": 0, "skipped": 0}

    video_list_set = set(video_list) if video_list else None

    for fpath in files:
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)

            text = data.get("transcription", {}).get("text", "")
            if not text or len(text.strip()) < min_text_length:
                continue  # Skip transcripts that are too short

            video_id = data.get("video_id", Path(fpath).stem)
            if video_list_set and video_id not in video_list_set:
                continue
            original_cat = data.get("category", "unknown")

            # Category inference
            if original_cat != "unknown" and original_cat in get_all_categories():
                inferred_cat = original_cat
                infer_stats["original"] += 1
            else:
                # Try title-based inference first
                inferred_cat = infer_category_from_title(video_id)
                if inferred_cat:
                    infer_stats["title"] += 1
                else:
                    # Cannot infer from title — skip if category specified (to avoid expensive LLM calls)
                    if category:
                        infer_stats["skipped"] += 1
                        continue
                    # Use LLM to infer in all-category mode
                    elif client:
                        inferred_cat = infer_category_with_llm(video_id, text, client)
                        infer_stats["llm"] += 1
                    else:
                        infer_stats["skipped"] += 1
                        continue

            # Filter category
            if category and inferred_cat != category:
                continue

            transcripts.append({
                "transcript_path": fpath,
                "video_id": video_id,
                "source": data.get("source", "unknown"),
                "category": inferred_cat,
                "video_path": data.get("video_path", ""),
                "text": text.strip(),
                "transcription": data.get("transcription", {}),
                "text_length": len(text.strip()),
            })

        except Exception as e:
            print(f"  ⚠️  Failed to load transcript {fpath}: {e}")

    # Sort by text length in descending order (prefer longer videos which generally contain more information)
    transcripts.sort(key=lambda x: x["text_length"], reverse=True)

    if max_videos > 0:
        transcripts = transcripts[:max_videos]

    print(f"  📄 Load {len(transcripts)} transcript files (category: {category or 'All'}）")
    print(f"     Inference statistics: Title match={infer_stats['title']}, LLM={infer_stats['llm']}, "
          f"Original={infer_stats['original']}, Skip={infer_stats['skipped']}")
    return transcripts


def load_transcripts_from_benchmark(
    transcript_dir: str,
    category: str | None = None,
    max_videos: int = 0,
    min_text_length: int = 2000,
    video_list: list[str] | None = None,
) -> list[dict]:
    """
    从 benchmark 嵌套目录Load转录文件。

    benchmark 结构: {transcript_dir}/{category}/{video_id}/{video_id}_transcript.json

    Args:
        transcript_dir: benchmark Root directory
        category: Filter category (None = All)
        max_videos: Maximum number to load (0 = All）
        min_text_length: Minimum transcript text length
        video_list: 指定Load的 video_id 列表（None = All）

    Returns:
        List of transcript records
    """
    transcripts = []

    # Recursive search *_transcript.json
    search_dirs = []
    if category:
        cat_dir = os.path.join(transcript_dir, category)
        if os.path.isdir(cat_dir):
            search_dirs.append(cat_dir)
    else:
        for cat in get_all_categories():
            cat_dir = os.path.join(transcript_dir, cat)
            if os.path.isdir(cat_dir):
                search_dirs.append(cat_dir)

    video_list_set = set(video_list) if video_list else None

    for sdir in search_dirs:
        for vid_dir_name in sorted(os.listdir(sdir)):
            vid_dir = os.path.join(sdir, vid_dir_name)
            if not os.path.isdir(vid_dir):
                continue

            if video_list_set and vid_dir_name not in video_list_set:
                continue

            transcript_path = os.path.join(vid_dir, f"{vid_dir_name}_transcript.json")
            if not os.path.exists(transcript_path):
                continue

            try:
                with open(transcript_path, "r", encoding="utf-8") as f:
                    data = json.load(f)

                text = data.get("transcription", {}).get("text", "")
                if not text or len(text.strip()) < min_text_length:
                    continue

                video_id = data.get("video_id", vid_dir_name)
                cat = data.get("category", "unknown")

                transcripts.append({
                    "transcript_path": transcript_path,
                    "video_id": video_id,
                    "original_video_id": data.get("original_video_id", ""),
                    "source": data.get("source", "unknown"),
                    "category": cat,
                    "video_path": data.get("video_path", ""),
                    "text": text.strip(),
                    "transcription": data.get("transcription", {}),
                    "text_length": len(text.strip()),
                })

            except Exception as e:
                print(f"  Warning: failed to load {transcript_path}: {e}")

    # If video_list is provided, order by video_list; otherwise sort by text length descending
    if video_list:
        order = {vid: i for i, vid in enumerate(video_list)}
        transcripts.sort(key=lambda x: order.get(x["video_id"], 9999))
    else:
        transcripts.sort(key=lambda x: x["text_length"], reverse=True)

    if max_videos > 0:
        transcripts = transcripts[:max_videos]

    print(f"  Loaded {len(transcripts)} transcripts (category: {category or 'all'}, benchmark mode)")
    return transcripts


def find_video_for_transcript(
    transcript: dict,
    video_dir: str,
    video_mapping: dict | None = None,
) -> str | None:
    """
    Try to locate the corresponding video file based on transcript record

    Search strategy:
    1. video_mapping lookup (from mapping.json)
    2. transcript['video_path'] exists directly and has a video extension
    3. Search under {video_dir}/benchmark/{category}/{video_id}/
    4. Fuzzy match by video_id under video_dir
    """
    video_id = transcript.get("video_id", "")

    # Strategy 1: Mapping lookup
    if video_mapping and video_id in video_mapping:
        mp = video_mapping[video_id]
        if os.path.exists(mp):
            return mp

    # Strategy 2: Direct path from transcript
    vp = transcript.get("video_path", "")
    if vp and os.path.exists(vp):
        ext = os.path.splitext(vp)[1].lower()
        if ext in (".mp4", ".mkv", ".webm", ".avi", ".mov", ".flv"):
            return vp

    if not video_id:
        return None

    # Strategy 3: Benchmark directory structure
    category = transcript.get("category", "")
    if category:
        benchmark_path = os.path.join(video_dir, "benchmark", category, video_id, f"{video_id}.mp4")
        if os.path.exists(benchmark_path):
            return benchmark_path

    # Strategy 4: Fuzzy search under video_dir
    stem = video_id.rsplit("_", 1)[0] if "_" in video_id else video_id

    for ext in ("mp4", "mkv", "webm"):
        matches = glob.glob(
            os.path.join(video_dir, "**", f"*{stem}*.{ext}"),
            recursive=True,
        )
        if matches:
            return matches[0]

    return None


def _safe_dirname(name: str, max_bytes: int = 200) -> str:
    """Truncate a directory/file name so its UTF-8 encoding stays within max_bytes."""
    encoded = name.encode("utf-8")
    if len(encoded) <= max_bytes:
        return name
    truncated = encoded[:max_bytes]
    # Avoid cutting in the middle of a multi-byte UTF-8 character
    return truncated.decode("utf-8", errors="ignore").rstrip()


def save_json(data: dict | list, path: str):
    """Save JSON file"""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_json(path: str) -> dict | list | None:
    """Load JSON 文件"""
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _mode_matches(data: dict | list | None, vision_mode: str, field: str = "mode") -> bool:
    """Validate whether cached data belongs to the requested caption mode."""
    if not isinstance(data, dict):
        return False

    actual_mode = data.get(field)
    if actual_mode:
        return actual_mode == vision_mode

    # Backward compatibility: old caches had no explicit mode marker and were pure API.
    return vision_mode == "api"


def _build_transcript_segments(
    transcript: dict,
    clips: list[dict],
    clip_data: dict | None = None,
) -> list[str]:
    """Align transcript text to clip windows, using timing when available."""
    num_clips = len(clips)
    if num_clips <= 0:
        return []

    full_text = transcript.get("text", "")
    total_duration = None
    if clip_data:
        total_duration = clip_data.get("video_duration") or clip_data.get("estimated_duration")

    return split_transcript_to_clips(
        full_text,
        num_clips,
        clip_ranges=clips,
        total_duration=total_duration,
    )


# ==============================================================================
# Phase A: Video segmentation and frame extraction
# ==============================================================================

def phase_a_segment(
    transcript: dict,
    video_dir: str,
    save_dir: str,
    clip_duration: float,
    skip_existing: bool,
    video_mapping: dict | None = None,
    max_video_duration_seconds: float = 0.0,
) -> dict | None:
    """
    Phase A: Video segmentation

    Output: {save_dir}/{video_id}_clips.json
    """
    video_id = transcript["video_id"]
    file_id = _safe_dirname(video_id)
    save_path = os.path.join(save_dir, f"{file_id}_clips.json")

    if skip_existing and os.path.exists(save_path):
        return load_json(save_path)

    video_path = find_video_for_transcript(transcript, video_dir, video_mapping)

    if video_path:
        # Video available: real segments
        video_duration = get_video_duration(video_path)
        if max_video_duration_seconds and video_duration > max_video_duration_seconds:
            result = {
                "video_id": video_id,
                "video_path": video_path,
                "video_available": True,
                "video_duration": video_duration,
                "clip_duration": clip_duration,
                "clips": [],
                "skip_reason": (
                    f"video_duration {video_duration:.1f}s > "
                    f"max_video_duration_seconds {max_video_duration_seconds:.1f}s"
                ),
                "skipped": True,
            }
            save_json(result, save_path)
            return result

        clips = segment_video(video_path, clip_duration)
        result = {
            "video_id": video_id,
            "video_path": video_path,
            "video_available": True,
            "video_duration": video_duration,
            "clip_duration": clip_duration,
            "clips": clips,
        }
    else:
        # Video unavailable: estimate virtual segments based on transcript text length
        text = transcript["text"]
        # Rough estimate: ~3 characters/sec for Chinese, ~2.5 words/sec for English
        word_count = len(text.split()) if any(c.isascii() for c in text[:20]) else len(text)
        estimated_duration = max(word_count / 2.5, 30)  # At least 30 seconds

        # Text-only mode uses larger clip duration (30s) to avoid excessive segments
        text_clip_duration = max(clip_duration, 30.0)
        max_virtual_clips = 120  # Limit 120 clips

        clips = []
        start = 0.0
        clip_num = 0
        while start < estimated_duration and clip_num < max_virtual_clips:
            end = min(start + text_clip_duration, estimated_duration)
            if end - start < 0.5:
                break
            clips.append({
                "clip_num": clip_num,
                "start_time": round(start, 3),
                "end_time": round(end, 3),
                "duration": round(end - start, 3),
            })
            start = end
            clip_num += 1

        result = {
            "video_id": video_id,
            "video_path": None,
            "video_available": False,
            "estimated_duration": estimated_duration,
            "clip_duration": clip_duration,
            "clips": clips,
        }

    save_json(result, save_path)
    return result


# ==============================================================================
# Phase B: Generate clip-level visual descriptions
# ==============================================================================

# In text-only mode it's unnecessary to call the API per clip; use transcript text directly for segment descriptions
MAX_CLIPS_FOR_QA = 120  # QA Use descriptions of up to 120 clips when generating
MAX_CLIPS_FOR_VIDEO = 2000  # 超过此Count的视频将被Skip（Video too long，API 成本过高）


class ClientPool:
    """Thread-safe LLM client pool, per-key semaphore isolates concurrency"""

    def __init__(self, clients: list[QALLMClient], per_key_concurrency: int = 20):
        self._clients = clients
        self._semaphores = [Semaphore(per_key_concurrency) for _ in clients]
        self._iter = cycle(range(len(clients)))
        self._lock = Lock()
        self.per_key_concurrency = per_key_concurrency

    def acquire(self) -> tuple[QALLMClient, int]:
        """Thread-safely get the next client and occupy its semaphore slot"""
        with self._lock:
            idx = next(self._iter)
        self._semaphores[idx].acquire()
        return self._clients[idx], idx

    def release(self, idx: int):
        """Release the semaphore slot of the specified client"""
        self._semaphores[idx].release()

    def get(self) -> QALLMClient:
        """Thread-safely get the next client (without using semaphore, for non-describe stages)"""
        with self._lock:
            idx = next(self._iter)
        return self._clients[idx]

    @property
    def primary(self) -> QALLMClient:
        """Return the first client (for non-describe stages)"""
        return self._clients[0]

    @property
    def total_concurrency(self) -> int:
        return self.per_key_concurrency * len(self._clients)

    def __len__(self):
        return len(self._clients)

    def acquire_by_model(self, model_keyword: str) -> tuple[QALLMClient, int] | None:
        """Acquire a client whose model name contains `model_keyword` (case-insensitive)."""
        kw = model_keyword.lower()
        for idx, c in enumerate(self._clients):
            if kw in c.model.lower():
                self._semaphores[idx].acquire()
                return c, idx
        return None


def _describe_one_clip(
    client_pool: ClientPool,
    clip: dict,
    clip_index: int,
    video_path: str | None,
    video_available: bool,
    transcript_seg: str,
    category: str,
    context_descs: list[str] | None,
    vision_mode: str,
    keye_client: KeyeClient | None,
    gemini_fallback_client: QALLMClient | None = None,
) -> dict:
    """
    Worker function: Generate visual descriptions for a single clip (thread-safe).

    Frame extraction (ffmpeg) is not limited by semaphores and can be highly concurrent.
    API calls acquire per-key semaphore slots via client_pool.acquire().
    """
    clip_idx = clip["clip_num"]

    sys_prompt, usr_prompt = build_clip_description_prompt(
        category=category,
        transcript_segment=transcript_seg,
        previous_descriptions=context_descs,
        clip_index=clip_index,
    )

    desc = ""
    keye_desc = ""
    caption_sources = []

    def _api_vision_fallback(clip_info, pool, s_prompt, u_prompt, v_path, t_seg):
        """Shared fallback: extract frames → Gemini API vision call."""
        _frames = extract_clip_frames(v_path, clip_info, fps=1.0, max_frames=8)
        if not _frames:
            raise RuntimeError(f"Frame extraction failed for clip {clip_info['clip_num']}")
        if gemini_fallback_client is None:
            raise RuntimeError("No Gemini fallback client configured")
        _resp = gemini_fallback_client.call_vision_json(s_prompt, u_prompt, _frames, detail="low")
        _d = _resp.get("clip_description", _resp.get("Clip Level Description", ""))
        if not _d and not _resp.get("_parse_error"):
            _d = _resp.get("raw_text", str(_resp))
        return _d

    try:
        if vision_mode == "keye":
            if video_available and video_path and keye_client is not None:
                keye_desc = keye_client.describe_clip(
                    video_path=video_path,
                    clip=clip,
                    category=category,
                    transcript_segment=transcript_seg,
                )
                desc = keye_desc
                caption_sources.append("keye")
            elif video_available and video_path:
                # Keye client unavailable but video exists → API vision fallback
                desc = _api_vision_fallback(clip, client_pool, sys_prompt, usr_prompt, video_path, transcript_seg)
                caption_sources.append("api_vision_fallback")
            else:
                raise RuntimeError("No video available for vision captioning")
        elif video_available and video_path:
            # Frame extraction is not limited by semaphores (ffmpeg concurrency-safe)
            frames = extract_clip_frames(video_path, clip, fps=1.0, max_frames=8)
            if frames:
                client, key_idx = client_pool.acquire()
                try:
                    response = client.call_vision_json(
                        sys_prompt, usr_prompt, frames, detail="low"
                    )
                finally:
                    client_pool.release(key_idx)
                caption_sources.append("api_vision")
            else:
                client, key_idx = client_pool.acquire()
                try:
                    response = client.call_text_json(sys_prompt, usr_prompt)
                finally:
                    client_pool.release(key_idx)
                caption_sources.append("api_text")
        else:
            client, key_idx = client_pool.acquire()
            try:
                response = client.call_text_json(sys_prompt, usr_prompt)
            finally:
                client_pool.release(key_idx)
            caption_sources.append("api_text")

        if vision_mode != "keye":
            desc = response.get("clip_description", response.get("Clip Level Description", ""))
            if not desc and not response.get("_parse_error"):
                desc = response.get("raw_text", str(response))

    except ContentFilterError as e:
        print(f"  ⚠️  Clip {clip_idx} content-filtered, attempting API vision fallback: {e}")
        try:
            if video_available and video_path:
                desc = _api_vision_fallback(clip, client_pool, sys_prompt, usr_prompt, video_path, transcript_seg)
                caption_sources.append("api_vision_fallback")
            else:
                raise RuntimeError("No video available")
        except Exception as e2:
            print(f"  ❌ Clip {clip_idx} API fallback also failed: {e2}")
            desc = f"[FAILED] {transcript_seg[:200]}"
            caption_sources.append("failed")

    except Exception as e:
        if vision_mode == "keye":
            print(f"  ⚠️  Clip {clip_idx} Keye caption failed: {e}")
            # Fallback to API vision when Keye fails
            try:
                if video_available and video_path:
                    desc = _api_vision_fallback(clip, client_pool, sys_prompt, usr_prompt, video_path, transcript_seg)
                    caption_sources.append("api_vision_fallback")
                    print(f"  ↪ Clip {clip_idx} API fallback OK")
                else:
                    raise RuntimeError("No video available")
            except Exception as e2:
                print(f"  ❌ Clip {clip_idx} API fallback also failed: {e2}")
                desc = f"[FAILED] {transcript_seg[:200]}"
                caption_sources.append("failed")
        else:
            print(f"  ⚠️  Clip {clip_idx} description generation failed: {e}")
            desc = f"[FAILED] {transcript_seg[:200]}"
            caption_sources.append("failed")

    return {
        "clip_num": clip_idx,
        "start_time": clip.get("start_time", 0),
        "end_time": clip.get("end_time", 0),
        "visual_description": desc,
        "keye_description": keye_desc,
        "transcript_segment": transcript_seg,
        "vision_used": video_available and video_path is not None,
        "caption_sources": caption_sources,
    }


def phase_b_describe(
    transcript: dict,
    clip_data: dict,
    client_pool: ClientPool,
    category: str,
    save_dir: str,
    skip_existing: bool,
    vision_mode: str = "api",
    describe_workers: int = 100,
    keye_clients: list | None = None,
    gemini_fallback_client: QALLMClient | None = None,
) -> dict | None:
    """
    Phase B: Generate visual descriptions for each clip

    Modes:
    - text-only: Use transcript segments directly as descriptions (no API calls), fast and zero-cost
    - api: Pure API captioning
    - keye: Pure local Keye captioning

    Output: {save_dir}/{video_id}_descriptions.json
    """
    video_id = transcript["video_id"]
    file_id = _safe_dirname(video_id)
    save_path = os.path.join(save_dir, f"{file_id}_descriptions.json")

    if skip_existing and os.path.exists(save_path):
        cached = load_json(save_path)
        if _mode_matches(cached, vision_mode):
            return cached
        print(f"  ↪ Ignore saved descriptions due to mode mismatch: requested={vision_mode}")

    clips = clip_data.get("clips", [])
    if not clips:
        return None

    full_text = transcript["text"]
    num_clips = len(clips)
    video_available = clip_data.get("video_available", False)
    video_path = clip_data.get("video_path")
    transcript_segments = _build_transcript_segments(transcript, clips, clip_data)

    # ----------------------------------------------------------------
    # text-only Mode: use transcript text directly for segment descriptions, no API calls
    # ----------------------------------------------------------------
    if vision_mode == "text-only":
        # For very long videos, we uniformly sample clips (instead of all)
        effective_num_clips = min(num_clips, MAX_CLIPS_FOR_QA)
        if effective_num_clips < num_clips:
            # Uniform sampling
            step = num_clips / effective_num_clips
            sampled_indices = [int(i * step) for i in range(effective_num_clips)]
            sampled_clips = [clips[i] for i in sampled_indices]
        else:
            sampled_clips = clips
            sampled_indices = list(range(num_clips))

        descriptions = []
        for idx, clip in zip(sampled_indices, sampled_clips):
            seg = transcript_segments[idx] if idx < len(transcript_segments) else ""
            descriptions.append({
                "clip_num": clip["clip_num"],
                "start_time": clip.get("start_time", 0),
                "end_time": clip.get("end_time", 0),
                "visual_description": f"[Transcript-based fallback] {seg}",
                "keye_description": "",
                "transcript_segment": seg,
                "vision_used": False,
                "caption_sources": ["transcript"],
            })

        result = {
            "video_id": video_id,
            "category": category,
            "num_clips": len(descriptions),
            "num_clips_total": num_clips,
            "video_available": False,
            "mode": "text-only",
            "descriptions": descriptions,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        save_json(result, save_path)
        print(f"  B. Description: {len(descriptions)} Segments (text-only, zero API calls)")
        return result

    # ----------------------------------------------------------------
    # API/Vision Mode: multithreaded concurrent API calls, no clip count limit
    # ----------------------------------------------------------------
    if vision_mode == "keye" and not keye_clients:
        raise ValueError("vision_mode=keye requires a configured Keye client")

    effective_clips = clips  # 不限制Count，所有 clip 都Description
    # 增量恢复：检查是否有中间缓存（部分Completed的Description）
    partial_save_path = save_path + ".partial"
    descriptions = []
    context_descs = []
    resume_from = 0

    if skip_existing and os.path.exists(partial_save_path):
        partial_data = load_json(partial_save_path)
        if _mode_matches(partial_data, vision_mode) and "descriptions" in partial_data:
            descriptions = partial_data["descriptions"]
            context_descs = [d["visual_description"] for d in descriptions]
            resume_from = len(descriptions)
            print(f"  ↪ Restore from incremental cache: Completed {resume_from}/{len(effective_clips)} clips")

    # Process by batches to maintain context window
    # per-key semaphore: Per-key independent rate limiting, no interference
    _primary_keye = keye_clients[0] if keye_clients else None
    if vision_mode == "keye":
        total_concurrency = max(1, _primary_keye.max_batch_size if _primary_keye else 1)
    else:
        total_concurrency = client_pool.total_concurrency
    batch_size = max(1, total_concurrency * 2)  # Per batch = 2Multiples of total concurrency
    total_clips = len(effective_clips)
    if vision_mode == "keye":
        print(
            f"  B. 开始Description: {total_clips} clips, {describe_workers} Thread, "
            f"Keye backend={_primary_keye.backend if _primary_keye else 'hf'}, "
            f"batch={_primary_keye.max_batch_size if _primary_keye else 1}, "
            f"submit={_primary_keye.max_concurrency if _primary_keye else 1}, "
            f"Batch size {batch_size}"
        )
    else:
        print(f"  B. 开始Description: {total_clips} clips, {describe_workers} Thread, "
              f"API Concurrency {client_pool.per_key_concurrency}/key x {len(client_pool)} keys = {total_concurrency} 总Concurrency, "
              f"Batch size {batch_size}")

    for batch_start in range(resume_from, total_clips, batch_size):
        batch = effective_clips[batch_start:batch_start + batch_size]
        recent_context = context_descs[-3:] if context_descs else None

        # Prepare arguments for each clip
        clip_args = []
        for i, clip in enumerate(batch):
            clip_idx = clip["clip_num"]
            transcript_seg = transcript_segments[clip_idx] if clip_idx < len(transcript_segments) else ""
            clip_args.append((clip, batch_start + i, transcript_seg))

        # 多ThreadConcurrency调用
        batch_results = []
        with ThreadPoolExecutor(max_workers=describe_workers) as pool:
            futures = {}
            for clip, global_idx, transcript_seg in clip_args:
                # Round-robin across GPU clients
                if keye_clients:
                    kc = keye_clients[global_idx % len(keye_clients)]
                else:
                    kc = None
                future = pool.submit(
                    _describe_one_clip,
                    client_pool=client_pool,
                    clip=clip,
                    clip_index=global_idx,
                    video_path=video_path,
                    video_available=video_available,
                    transcript_seg=transcript_seg,
                    category=category,
                    context_descs=recent_context,
                    vision_mode=vision_mode,
                    keye_client=kc,
                    gemini_fallback_client=gemini_fallback_client,
                )
                futures[future] = clip

            for future in as_completed(futures):
                try:
                    result_item = future.result()
                    batch_results.append(result_item)
                except Exception as e:
                    clip = futures[future]
                    print(f"  ⚠️  Clip {clip['clip_num']} worker exception: {e}")
                    clip_idx = clip["clip_num"]
                    tseg = transcript_segments[clip_idx] if clip_idx < len(transcript_segments) else ""
                    batch_results.append({
                        "clip_num": clip_idx,
                        "start_time": clip.get("start_time", 0),
                        "end_time": clip.get("end_time", 0),
                        "visual_description": f"[Description generation failed] {tseg[:200]}",
                        "keye_description": "",
                        "transcript_segment": tseg,
                        "vision_used": False,
                        "caption_sources": ["transcript"],
                    })

        # Sort by clip_num to preserve chronological order
        batch_results.sort(key=lambda x: x["clip_num"])
        descriptions.extend(batch_results)
        context_descs.extend([r["visual_description"] for r in batch_results])

        # Incremental save: write partial cache after each batch completes
        partial_result = {
            "video_id": video_id,
            "category": category,
            "num_clips": len(descriptions),
            "num_clips_total": num_clips,
            "video_available": video_available,
            "mode": vision_mode,
            "descriptions": descriptions,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "_partial": True,
        }
        save_json(partial_result, partial_save_path)

        # Progress
        done = len(descriptions)
        print(f"    Description进度: {done}/{total_clips}")

        # Inter-batch cooldown: give rate limiter time to recover
        if done < total_clips and vision_mode != "keye":
            time.sleep(2.0)

    result = {
        "video_id": video_id,
        "category": category,
        "num_clips": len(descriptions),
        "num_clips_total": num_clips,
        "video_available": video_available,
        "mode": vision_mode,
        "descriptions": descriptions,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    save_json(result, save_path)

    # Clean up incremental cache
    if os.path.exists(partial_save_path):
        os.remove(partial_save_path)

    return result


# ==============================================================================
# Phase C: QA Generate (correct answer first)
# ==============================================================================


def _compute_qa_segments(n_clips: int, n_questions: int) -> list[tuple[int, int]]:
    """Divide clips into n_questions roughly-equal segments.

    Returns [(start_idx, end_idx), ...] where end_idx is exclusive.
    """
    if n_questions <= 0 or n_clips <= 0:
        return []
    seg_size = n_clips / n_questions
    segments = []
    for i in range(n_questions):
        s = int(i * seg_size)
        e = int((i + 1) * seg_size)
        segments.append((s, min(e, n_clips)))
    return segments


def phase_c_generate_qa(
    transcript: dict,
    desc_data: dict,
    client: QALLMClient,
    category: str,
    save_dir: str,
    skip_existing: bool,
    qa_per_video: int = 5,
) -> dict | None:
    """
    Phase C: Generate QA (question + correct answer)

    Output: {save_dir}/{video_id}_qa_raw.json
    """
    video_id = transcript["video_id"]
    file_id = _safe_dirname(video_id)
    save_path = os.path.join(save_dir, f"{file_id}_qa_raw.json")

    if skip_existing and os.path.exists(save_path):
        cached = load_json(save_path)
        if _mode_matches(cached, desc_data.get("mode", "api"), field="caption_mode"):
            return cached
        print(f"  ↪ Ignore saved QA raw due to caption mode mismatch: requested={desc_data.get('mode', 'api')}")

    descriptions = desc_data.get("descriptions", [])
    if not descriptions:
        return None

    clip_desc_list = [d["visual_description"] for d in descriptions]
    full_text = transcript["text"]

    sys_prompt, usr_prompt = build_qa_generation_prompt(
        category=category,
        video_id=video_id,
        clip_descriptions=clip_desc_list,
        full_transcript=full_text,
    )

    # Append quantity requirement to end of user prompt
    usr_prompt += f"\n\nPlease generate {qa_per_video} questions."

    try:
        response = client.call_text_json(sys_prompt, usr_prompt)

        questions = response.get("questions", [])
        if not questions and "items" in response:
            questions = response["items"]
        if not questions:
            # Attempt to parse from raw_text
            print(f"  ⚠️  {video_id}: QA JSON Parse error, attempting second parse")
            raw = response.get("raw_text", "")
            if raw:
                # Try again
                response2 = client.call_text_json(
                    sys_prompt,
                    usr_prompt + "\n\nPlease ensure output is strict JSON.",
                )
                questions = response2.get("questions", [])

        if not questions:
            print(f"  ❌ {video_id}: Failed to generate any QA")
            return None

    except Exception as e:
        print(f"  ❌ {video_id}: QA Generation failed: {e}")
        return None

    result = {
        "video_id": video_id,
        "category": category,
        "caption_mode": desc_data.get("mode", "api"),
        "qa_model": client.model,
        "num_questions": len(questions),
        "questions": questions,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    save_json(result, save_path)
    print(f"  ✅ {video_id}: Generate {len(questions)} QA items")
    return result


def phase_c_generate_qa_segmented(
    transcript: dict,
    desc_data: dict,
    client: QALLMClient,
    category: str,
    save_dir: str,
    skip_existing: bool,
    qa_per_video: int,
) -> dict | None:
    """
    Phase C (long-video variant): Divide the video into `qa_per_video` segments
    and generate exactly 1 question per segment. Questions are pre-bound to
    their source clip range via `_source_segment`.

    Output: {save_dir}/{video_id}_qa_raw.json (same format as phase_c_generate_qa)
    """
    video_id = transcript["video_id"]
    file_id = _safe_dirname(video_id)
    save_path = os.path.join(save_dir, f"{file_id}_qa_raw.json")

    if skip_existing and os.path.exists(save_path):
        cached = load_json(save_path)
        if _mode_matches(cached, desc_data.get("mode", "api"), field="caption_mode"):
            return cached
        print(f"  ↪ Ignore saved QA raw due to caption mode mismatch: requested={desc_data.get('mode', 'api')}")

    descriptions = desc_data.get("descriptions", [])
    if not descriptions:
        return None

    n_clips = len(descriptions)
    segments = _compute_qa_segments(n_clips, qa_per_video)
    if not segments:
        return None

    all_questions: list[dict] = []
    full_text = transcript.get("text", "") or ""

    for seg_idx, (s, e) in enumerate(segments):
        seg_descs = descriptions[s:e]
        if not seg_descs:
            continue
        seg_desc_list = [d["visual_description"] for d in seg_descs]

        # Segment-local transcript: join transcript_segment from this segment's clips
        seg_transcript_parts = [
            d.get("transcript_segment", "") for d in seg_descs if d.get("transcript_segment")
        ]
        seg_transcript = "\n".join(seg_transcript_parts).strip()
        if not seg_transcript:
            # Fallback: proportional slice of full transcript
            seg_start_frac = s / n_clips
            seg_end_frac = e / n_clips
            tlen = len(full_text)
            seg_transcript = full_text[int(tlen * seg_start_frac):int(tlen * seg_end_frac)]

        sys_prompt, usr_prompt = build_qa_generation_prompt(
            category=category,
            video_id=video_id,
            clip_descriptions=seg_desc_list,
            full_transcript=seg_transcript,
        )
        # Override quantity requirement
        usr_prompt += (
            f"\n\nThis is segment {seg_idx + 1} of {len(segments)} from a long video "
            f"(covering clips [{s}, {e - 1}] in the full video, re-indexed as [Clip 0]..[Clip {len(seg_desc_list) - 1}] above). "
            f"Please generate exactly 1 high-quality question based ONLY on the clip descriptions and transcript shown above."
        )

        try:
            response = client.call_text_json(sys_prompt, usr_prompt)
            questions = response.get("questions", [])
            if not questions and "items" in response:
                questions = response["items"]
            if not questions:
                # Retry once with stricter instructions
                print(f"  ⚠️  {video_id}: segment {seg_idx} empty, retrying")
                response2 = client.call_text_json(
                    sys_prompt,
                    usr_prompt + "\n\nOutput strict JSON with a 'questions' array containing exactly 1 item.",
                )
                questions = response2.get("questions", [])
            if not questions:
                print(f"  ❌ {video_id}: segment {seg_idx} failed to generate")
                continue
        except Exception as exc:
            print(f"  ❌ {video_id}: segment {seg_idx} error: {exc}")
            continue

        # Take only the first question; bind its source segment (absolute clip indices)
        q = questions[0]
        q["_source_segment"] = [s, e - 1]  # inclusive absolute clip range
        all_questions.append(q)

    if not all_questions:
        print(f"  ❌ {video_id}: Failed to generate any segmented QA")
        return None

    result = {
        "video_id": video_id,
        "category": category,
        "caption_mode": desc_data.get("mode", "api"),
        "qa_model": client.model,
        "num_questions": len(all_questions),
        "questions": all_questions,
        "generation_mode": "segmented",
        "segment_count": len(segments),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    save_json(result, save_path)
    print(f"  ✅ {video_id}: Segmented generate {len(all_questions)}/{len(segments)} QA items")
    return result


def phase_c_match_clips(
    transcript: dict,
    qa_data: dict,
    desc_data: dict,
    client: QALLMClient,
    category: str,
    save_dir: str,
    skip_existing: bool,
) -> dict | None:
    """
    Match generated QA items to supporting clip indices using clip captions.

    Output: {save_dir}/{video_id}_qa_matched.json
    """
    video_id = transcript["video_id"]
    file_id = _safe_dirname(video_id)
    save_path = os.path.join(save_dir, f"{file_id}_qa_matched.json")

    if skip_existing and os.path.exists(save_path):
        cached = load_json(save_path)
        if _mode_matches(cached, qa_data.get("caption_mode", "api"), field="caption_mode"):
            return cached
        print(f"  ↪ Ignore saved QA matched due to caption mode mismatch: requested={qa_data.get('caption_mode', 'api')}")

    questions = qa_data.get("questions", [])
    descriptions = desc_data.get("descriptions", [])
    if not questions or not descriptions:
        return None

    clip_desc_list = [d["visual_description"] for d in descriptions]
    sys_prompt, usr_prompt = build_clip_matching_prompt(
        category=category,
        video_id=video_id,
        clip_descriptions=clip_desc_list,
        questions=questions,
    )

    try:
        response = client.call_text_json(sys_prompt, usr_prompt)
        matches = response.get("matches", [])
        if not matches and "items" in response:
            matches = response["items"]
    except Exception as e:
        print(f"  ❌ {video_id}: Clip matching failed: {e}")
        return None

    position_to_clip_num = {
        idx: int(desc.get("clip_num", idx))
        for idx, desc in enumerate(descriptions)
    }
    match_map: dict[int, list[int]] = {}
    position_map: dict[int, list[int]] = {}
    for item in matches:
        try:
            qidx = int(item.get("question_index"))
        except Exception:
            continue
        raw_indices = item.get("relevant_clips", [])
        indices = []
        for idx in raw_indices:
            try:
                idx_int = int(idx)
            except Exception:
                continue
            if 0 <= idx_int < len(descriptions):
                indices.append(idx_int)
        indices = sorted(set(indices))
        # Force contiguous: fill gaps between min and max
        if indices:
            indices = list(range(min(indices), max(indices) + 1))
            indices = [i for i in indices if 0 <= i < len(descriptions)]
        position_map[qidx] = indices
        match_map[qidx] = sorted({position_to_clip_num[i] for i in indices})

    merged_questions = []
    for qidx, q in enumerate(questions):
        q_new = dict(q)
        relevant_clips = match_map.get(qidx, [])
        matched_positions = position_map.get(qidx, [])
        span_summaries = summarize_clip_spans(
            relevant_clips,
            clips=[{"clip_num": d.get("clip_num", i), "start_time": d.get("start_time", 0.0), "end_time": d.get("end_time", 0.0)} for i, d in enumerate(descriptions)],
            transcript_segments=[d.get("transcript_segment", "") for d in descriptions],
        )
        q_new["relevant_clips"] = relevant_clips
        q_new["matched_description_indices"] = matched_positions
        q_new["relevant_clip_spans"] = [
            [span["clip_start"], span["clip_end"]] for span in span_summaries
        ]
        q_new["time_spans"] = [
            [span["start_time"], span["end_time"]] for span in span_summaries
        ]
        q_new["supporting_transcript"] = "\n".join(
            span["transcript_text"] for span in span_summaries if span["transcript_text"]
        ).strip()
        merged_questions.append(q_new)

    result = {
        "video_id": video_id,
        "category": category,
        "caption_mode": qa_data.get("caption_mode", "api"),
        "num_questions": len(merged_questions),
        "questions": merged_questions,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    save_json(result, save_path)
    print(f"  ✅ {video_id}: Matched clips for {len(merged_questions)} QA items")
    return result


def phase_c_match_clips_narrowed(
    transcript: dict,
    qa_data: dict,
    desc_data: dict,
    client: QALLMClient,
    category: str,
    save_dir: str,
    skip_existing: bool,
) -> dict | None:
    """
    Phase C match variant for segmented QA: each question already carries
    `_source_segment = [s, e]` (absolute clip range). This function refines
    `relevant_clips` WITHIN that segment by sending only segment-local clips
    to the matching LLM (no truncation, high precision). Falls back to the
    full segment range on failure.

    Output: {save_dir}/{video_id}_qa_matched.json (same format as phase_c_match_clips)
    """
    video_id = transcript["video_id"]
    file_id = _safe_dirname(video_id)
    save_path = os.path.join(save_dir, f"{file_id}_qa_matched.json")

    if skip_existing and os.path.exists(save_path):
        cached = load_json(save_path)
        if _mode_matches(cached, qa_data.get("caption_mode", "api"), field="caption_mode"):
            return cached

    questions = qa_data.get("questions", [])
    descriptions = desc_data.get("descriptions", [])
    if not questions or not descriptions:
        return None

    n_clips = len(descriptions)

    merged_questions: list[dict] = []
    for qidx, q in enumerate(questions):
        q_new = dict(q)
        source_seg = q.get("_source_segment")
        if not source_seg or len(source_seg) != 2:
            # No binding info, fall back to whole range
            s_abs, e_abs = 0, n_clips - 1
        else:
            s_abs, e_abs = int(source_seg[0]), int(source_seg[1])
        s_abs = max(0, min(s_abs, n_clips - 1))
        e_abs = max(s_abs, min(e_abs, n_clips - 1))

        segment_descs = descriptions[s_abs:e_abs + 1]
        seg_desc_list = [d["visual_description"] for d in segment_descs]

        # Default: use the full segment range
        refined_local_indices = list(range(len(segment_descs)))

        # Try to refine via LLM matching on segment-local clips
        try:
            single_q = [q]  # Only this question, with re-indexed local clips
            sys_prompt, usr_prompt = build_clip_matching_prompt(
                category=category,
                video_id=video_id,
                clip_descriptions=seg_desc_list,
                questions=single_q,
            )
            usr_prompt += (
                f"\n\nNote: These clips are from a specific segment of a longer video. "
                f"All clips shown are candidates for the question. Select the minimal contiguous range."
            )
            response = client.call_text_json(sys_prompt, usr_prompt)
            matches = response.get("matches", []) or response.get("items", [])
            if matches:
                raw_indices = matches[0].get("relevant_clips", [])
                local_indices = []
                for idx in raw_indices:
                    try:
                        idx_int = int(idx)
                    except Exception:
                        continue
                    if 0 <= idx_int < len(segment_descs):
                        local_indices.append(idx_int)
                if local_indices:
                    local_indices = sorted(set(local_indices))
                    # Force contiguous
                    local_indices = list(range(min(local_indices), max(local_indices) + 1))
                    refined_local_indices = local_indices
        except Exception as exc:
            print(f"  ⚠️  {video_id}: narrowed match failed for q{qidx}, using full segment: {exc}")

        # Convert local indices back to absolute clip indices
        abs_position_indices = [s_abs + li for li in refined_local_indices]
        relevant_clip_nums = sorted({
            int(descriptions[pos].get("clip_num", pos)) for pos in abs_position_indices
        })

        span_summaries = summarize_clip_spans(
            relevant_clip_nums,
            clips=[
                {
                    "clip_num": d.get("clip_num", i),
                    "start_time": d.get("start_time", 0.0),
                    "end_time": d.get("end_time", 0.0),
                }
                for i, d in enumerate(descriptions)
            ],
            transcript_segments=[d.get("transcript_segment", "") for d in descriptions],
        )

        q_new["relevant_clips"] = relevant_clip_nums
        q_new["matched_description_indices"] = abs_position_indices
        q_new["relevant_clip_spans"] = [
            [span["clip_start"], span["clip_end"]] for span in span_summaries
        ]
        q_new["time_spans"] = [
            [span["start_time"], span["end_time"]] for span in span_summaries
        ]
        q_new["supporting_transcript"] = "\n".join(
            span["transcript_text"] for span in span_summaries if span["transcript_text"]
        ).strip()
        merged_questions.append(q_new)

    result = {
        "video_id": video_id,
        "category": category,
        "caption_mode": qa_data.get("caption_mode", "api"),
        "num_questions": len(merged_questions),
        "questions": merged_questions,
        "matching_mode": "narrowed",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    save_json(result, save_path)
    print(f"  ✅ {video_id}: Narrowed-matched clips for {len(merged_questions)} QA items")
    return result


# ==============================================================================
# Stage D: 干扰项Generate
# ==============================================================================

def _pick_num_options(qi: int) -> int:
    """
    Pick the number of options for a question using mixed strategy.
    Target distribution: ~40% 4-options, ~35% 6-options, ~25% 7-options.
    Uses a deterministic cycle pattern to ensure balanced distribution.
    """
    # Pattern of 20 items: 8x4, 7x6, 5x7
    pattern = [4, 6, 4, 7, 4, 6, 4, 6, 7, 4, 6, 4, 7, 6, 4, 6, 7, 4, 7, 6]
    return pattern[qi % len(pattern)]


def phase_d_distractors(
    transcript: dict,
    qa_data: dict,
    client: QALLMClient,
    category: str,
    save_dir: str,
    skip_existing: bool,
) -> dict | None:
    """
    Stage D: Generate distractors for each QA, assemble into multi-option format.

    Supports:
    - Variable option counts (4, 6, or 7 options per question)
    - Single-select and multi-select question types
    - Enhanced distractor diversity with 7 misconception strategies

    Output: {save_dir}/{video_id}_qa_final.json
    """
    video_id = transcript["video_id"]
    file_id = _safe_dirname(video_id)
    save_path = os.path.join(save_dir, f"{file_id}_qa_final.json")

    if skip_existing and os.path.exists(save_path):
        cached = load_json(save_path)
        if _mode_matches(cached, qa_data.get("caption_mode", "api"), field="caption_mode"):
            return cached
        print(f"  ↪ Ignore saved QA final due to caption mode mismatch: requested={qa_data.get('caption_mode', 'api')}")

    questions = qa_data.get("questions", [])
    if not questions:
        return None

    final_questions = []

    for qi, q in enumerate(questions):
        question_text = q.get("question", "")
        question_type = q.get("question_type", "single_select")
        sub_domain = q.get("sub_domain", get_sub_domains(category)[0])
        relevant_clips = q.get("relevant_clips", [])
        difficulty = q.get("difficulty", "intermediate")

        # Handle both single and multi-select correct answers
        if question_type == "multi_select":
            correct_answers_list = q.get("correct_answers", [])
            if not correct_answers_list:
                # Fallback: treat as single-select
                correct_answers_list = [q.get("correct_answer", "")]
                question_type = "single_select"
            correct_answer_text = " | ".join(correct_answers_list)
        else:
            correct_answer_text = q.get("correct_answer", "")
            correct_answers_list = [correct_answer_text]

        if not question_text or not correct_answer_text:
            continue

        # Determine number of options
        num_options = _pick_num_options(qi)
        num_correct = len(correct_answers_list)
        num_distractors = num_options - num_correct

        sys_prompt, usr_prompt = build_distractor_prompt(
            category=category,
            sub_domain=sub_domain,
            question=question_text,
            correct_answer=correct_answer_text,
            num_distractors=num_distractors,
            question_type=question_type,
        )

        try:
            response = client.call_text_json(sys_prompt, usr_prompt)
            distractors_raw = response.get("distractors", [])

            if len(distractors_raw) < num_distractors:
                print(f"  ⚠️  Q{qi}: Not enough distractors (got {len(distractors_raw)}, need {num_distractors}), padding")
                while len(distractors_raw) < num_distractors:
                    distractors_raw.append({
                        "text": f"All of the above analyses are incorrect; the real reason is unrelated to technique selection (padding {len(distractors_raw) + 1})",
                        "misconception_type": "generic_padding",
                    })

            distractor_texts = [d.get("text", str(d)) for d in distractors_raw[:num_distractors]]
            misconception_types = [d.get("misconception_type", "unknown") for d in distractors_raw[:num_distractors]]

        except Exception as e:
            print(f"  ⚠️  Q{qi}: Distractor generation failed: {e}")
            fallback_texts = [
                "This technique choice is purely due to technical limitations, not intentional",
                "This effect can be implemented more simply; current method is overly complex",
                "All the above analyses are inaccurate; the actual purpose is to save production costs",
                "The visual element described is a standard convention with no special artistic intent",
                "This is a post-production artifact rather than a deliberate creative choice",
                "The technique serves a purely functional purpose and carries no aesthetic meaning",
            ]
            fallback_types = [
                "technical_misread", "over_simplification", "cause_effect_inversion",
                "scope_error", "temporal_confusion", "partial_truth",
            ]
            distractor_texts = fallback_texts[:num_distractors]
            misconception_types = fallback_types[:num_distractors]

        # Assemble options (dynamically sized labels)
        all_options = [
            {"text": ca, "is_correct": True} for ca in correct_answers_list
        ] + [
            {"text": d, "is_correct": False} for d in distractor_texts
        ]

        random.shuffle(all_options)

        labels = [chr(65 + i) for i in range(len(all_options))]  # A, B, C, D, E, F, G
        options = {}
        correct_labels = []
        for idx, opt in enumerate(all_options):
            label = labels[idx]
            options[label] = opt["text"]
            if opt["is_correct"]:
                correct_labels.append(label)

        final_q = {
            "question": question_text,
            "question_type": question_type,
            "num_options": len(all_options),
            "options": options,
            "correct_answer": correct_labels if question_type == "multi_select" else correct_labels[0],
            "correct_answer_text": correct_answers_list if question_type == "multi_select" else correct_answers_list[0],
            "difficulty": difficulty,
            "sub_domain": sub_domain,
            "relevant_clips": relevant_clips,
            "matched_description_indices": q.get("matched_description_indices", []),
            "relevant_clip_spans": q.get("relevant_clip_spans", []),
            "time_spans": q.get("time_spans", []),
            "supporting_transcript": q.get("supporting_transcript", ""),
            "misconception_types": dict(zip(
                [l for l, o in zip(labels, all_options) if not o["is_correct"]],
                misconception_types,
            )),
        }
        final_questions.append(final_q)

        # Rate control
        if qi < len(questions) - 1:
            time.sleep(0.5)

    result = {
        "video_id": video_id,
        "category": category,
        "caption_mode": qa_data.get("caption_mode", "api"),
        "num_questions": len(final_questions),
        "questions": final_questions,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    save_json(result, save_path)
    opt_counts = {}
    for fq in final_questions:
        n = fq["num_options"]
        opt_counts[n] = opt_counts.get(n, 0) + 1
    multi_count = sum(1 for fq in final_questions if fq["question_type"] == "multi_select")
    print(f"  ✅ {video_id}: Completed {len(final_questions)} QA items "
          f"(options: {opt_counts}, multi-select: {multi_count})")
    return result


# ==============================================================================
# Stage E: Video clip extraction
# ==============================================================================

def phase_e_extract(
    transcript: dict,
    clip_data: dict,
    qa_final: dict,
    video_dir: str,
    output_dir: str,
    category: str,
    skip_existing: bool,
) -> dict | None:
    """
    Stage E: Stitch video clips based on QA's relevant_clips

    Output: {output_dir}/{category}/{video_id}/{video_id}_q{n}.mp4
    """
    video_id = transcript["video_id"]
    file_id = _safe_dirname(video_id)

    if not clip_data.get("video_available"):
        print(f"  ⏭️  {video_id}: 视频不可用，Skip片段提取")
        # Still save QA data (no video clips)
        qa_output_path = os.path.join(output_dir, category, file_id, f"{file_id}_qa.json")
        save_json(qa_final, qa_output_path)
        return qa_final

    video_path = clip_data["video_path"]
    clips = clip_data["clips"]
    questions = qa_final.get("questions", [])
    video_out_dir = os.path.join(output_dir, category, file_id)

    for qi, q in enumerate(questions):
        clip_indices = q.get("relevant_clips", [])
        if not clip_indices:
            continue

        output_mp4 = os.path.join(video_out_dir, f"{file_id}_q{qi}.mp4")
        if skip_existing and os.path.exists(output_mp4):
            # MP4 Already exists, still need to backfill video_clip field
            q["video_clip"] = os.path.relpath(output_mp4, output_dir)
            continue

        success = merge_clips(
            video_path=video_path,
            clip_indices=clip_indices,
            clips=clips,
            output_path=output_mp4,
        )

        if success:
            q["video_clip"] = os.path.relpath(output_mp4, output_dir)
        else:
            q["video_clip"] = None

    # Save QA JSON
    qa_output_path = os.path.join(video_out_dir, f"{file_id}_qa.json")
    save_json(qa_final, qa_output_path)

    return qa_final


# ==============================================================================
# Phase F: Transcribe merged QA clips with FunASR
# ==============================================================================

FUNASR_WORKER_SCRIPT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "scripts", "funasr_clip_worker.py",
)

def phase_f_transcribe_clips(
    qa_data: dict,
    output_dir: str,
    category: str,
    skip_existing: bool,
    funasr_python: str,
    funasr_device: str = "auto",
) -> dict | None:
    """
    Phase F: Transcribe merged QA video clips with FunASR.

    For each question's merged clip, extract audio and run ASR to determine
    whether the clip contains narration/commentary.
    """
    video_id = qa_data.get("video_id", "")
    file_id = _safe_dirname(video_id)
    questions = qa_data.get("questions", [])
    if not questions:
        return qa_data

    # Collect clip paths that need transcription
    clips_to_transcribe = []
    for qi, q in enumerate(questions):
        if skip_existing and q.get("clip_transcript"):
            continue
        video_clip = q.get("video_clip")
        if not video_clip:
            continue
        full_path = os.path.join(output_dir, video_clip)
        if os.path.exists(full_path):
            clips_to_transcribe.append((qi, full_path))

    if not clips_to_transcribe:
        print(f"  F. Transcribe: nothing to do (all done or no clips)")
        return qa_data

    # Write manifest for the subprocess worker
    import tempfile as _tmpmod
    manifest_dir = _tmpmod.mkdtemp(prefix="funasr_manifest_")
    manifest_path = os.path.join(manifest_dir, "clips.json")
    output_path = os.path.join(manifest_dir, "results.json")

    clip_paths = [path for _, path in clips_to_transcribe]
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(clip_paths, f, ensure_ascii=False)

    # Resolve "auto" device: pick last available GPU
    if funasr_device == "auto":
        import torch as _torch
        if _torch.cuda.is_available():
            funasr_device = f"cuda:{_torch.cuda.device_count() - 1}"
        else:
            funasr_device = "cpu"

    try:
        result = subprocess.run(
            [
                funasr_python,
                FUNASR_WORKER_SCRIPT,
                "--clips-json", manifest_path,
                "--output-json", output_path,
                "--device", funasr_device,
            ],
            capture_output=True,
            text=True,
            timeout=600,  # 10 min max for a batch
        )

        if result.returncode != 0:
            print(f"  ⚠️  FunASR worker failed: {result.stderr[-300:]}")
            return qa_data

        with open(output_path, "r", encoding="utf-8") as f:
            transcripts = json.load(f)

        # Map results back to questions
        path_to_result = {r["path"]: r for r in transcripts}
        applied = 0
        for qi, full_path in clips_to_transcribe:
            tr = path_to_result.get(full_path)
            if tr:
                questions[qi]["clip_transcript"] = {
                    "model": "FunAudioLLM/Fun-ASR-Nano-2512",
                    "text": tr.get("text", ""),
                    "has_narration": tr.get("has_narration", False),
                    "created_at": datetime.now(timezone.utc).isoformat(),
                }
                applied += 1

        print(f"  F. Transcribe: {applied}/{len(clips_to_transcribe)} clips transcribed")

    except subprocess.TimeoutExpired:
        print(f"  ⚠️  FunASR worker timed out")
    except Exception as e:
        print(f"  ⚠️  FunASR transcription error: {e}")
    finally:
        shutil.rmtree(manifest_dir, ignore_errors=True)

    # Save updated QA JSON
    video_out_dir = os.path.join(output_dir, category, file_id)
    qa_output_path = os.path.join(video_out_dir, f"{file_id}_qa.json")
    save_json(qa_data, qa_output_path)

    return qa_data


# ==============================================================================
# Main pipeline
# ==============================================================================

def run_pipeline(
    category: str,
    phase: str,
    model: str,
    transcript_dir: str,
    video_dir: str,
    output_dir: str,
    max_videos: int,
    qa_per_video: int,
    clip_duration: float,
    describe_workers: int,
    skip_existing: bool,
    vision_mode: str,
    env_path: str,
    key_name: str,
    per_key_concurrency: int = 20,
    min_text_length: int = 2000,
    max_video_duration_seconds: float = 1800.0,
    video_list: list[str] | None = None,
    benchmark_mode: bool = False,
    extra_api_keys: list[str] | None = None,
    keye_model_dir: str = str(DEFAULT_KEYE_MODEL_DIR),
    keye_site_packages: str = str(DEFAULT_KEYE_SITE_PACKAGES),
    keye_max_concurrency: int = 1,
    keye_clip_fps: float = 1.0,
    keye_clip_max_frames: int = 16,
    keye_max_new_tokens: int = 256,
    keye_no_flash_attn: bool = False,
    keye_backend: str = "hf",
    keye_max_batch_size: int = 4,
    keye_batch_wait_ms: int = 30,
    funasr_python: str = "",
    funasr_device: str = "cuda:0",
    target_questions: int = 0,
):
    """运行 QA Generate流水线"""

    print(f"\n{'='*70}")
    print(f"  QA Benchmark Generate流水线")
    print(f"  Category: {category}")
    print(f"  Phase: {phase}")
    print(f"  Model: {model}")
    print(f"  Vision Mode: {vision_mode}")
    if benchmark_mode:
        print(f"  Benchmark Mode: ON")
    print(f"{'='*70}\n")

    # Load API 客户端（支持多 key）
    primary_client = create_client(model=model, env_path=env_path, key_name=key_name)
    all_clients = [primary_client]
    if extra_api_keys:
        for ek in extra_api_keys:
            extra_client = QALLMClient(api_key=ek, model=model)
            all_clients.append(extra_client)
    client_pool = ClientPool(all_clients, per_key_concurrency=per_key_concurrency)
    client = client_pool.primary  # 兼容：非 describe Phase用主客户端

    # Dedicated Gemini client for vision fallback (Keye failure → Gemini API vision)
    gemini_fallback_client: QALLMClient | None = None
    gemini_model_name = next((m.strip() for m in model.split(",") if "gemini" in m.lower()), None)
    if gemini_model_name:
        gemini_fallback_client = QALLMClient(
            api_key=primary_client.api_key,
            model=gemini_model_name,
            base_url=primary_client.base_url,
        )
        print(f"  Gemini fallback client ready (model={gemini_model_name})")
    print(
        f"  API client ready (model={model}, keys={len(all_clients)}, "
        f"per-key-concurrency={per_key_concurrency}, total={client_pool.total_concurrency})"
    )

    keye_clients = None
    if vision_mode == "keye":
        import torch
        gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        # Use only GPU 0 for Keye to avoid meta-tensor issues on secondary GPUs.
        # GPU 1 is reserved for FunASR.
        keye_clients = [KeyeClient(
            model_dir=keye_model_dir,
            site_packages=keye_site_packages,
            max_concurrency=keye_max_concurrency,
            clip_fps=keye_clip_fps,
            clip_max_frames=keye_clip_max_frames,
            max_new_tokens=keye_max_new_tokens,
            disable_flash_attn=keye_no_flash_attn,
            backend=keye_backend,
            max_batch_size=keye_max_batch_size,
            batch_wait_ms=keye_batch_wait_ms,
            device="cuda:0",
        )]
        print(
            f"  Keye client ready "
            f"(GPU=0, backend={keye_backend}, max_concurrency={keye_max_concurrency}, "
            f"max_batch_size={keye_max_batch_size}, clip_fps={keye_clip_fps}, "
            f"clip_max_frames={keye_clip_max_frames})"
        )

    # 需要执行的Phase
    all_phases = ["segment", "describe", "generate", "distract", "extract", "transcribe"]
    if phase == "all":
        phases_to_run = all_phases
    else:
        phases_to_run = [p.strip() for p in phase.split(",")]

    # Load video mapping if available (for resolving video paths)
    video_mapping = None
    mapping_path = os.path.join(video_dir, "benchmark", "mapping.json")
    if os.path.exists(mapping_path):
        mapping_data = load_json(mapping_path)
        if isinstance(mapping_data, list):
            video_mapping = {m["new_id"]: m["video_path"] for m in mapping_data if "new_id" in m and "video_path" in m}
            print(f"  Loaded video mapping: {len(video_mapping)} entries")

    # Load转录
    if benchmark_mode:
        transcripts = load_transcripts_from_benchmark(
            transcript_dir, category, max_videos,
            min_text_length=min_text_length,
            video_list=video_list,
        )
    else:
        transcripts = load_transcripts(
            transcript_dir, category, max_videos, client=client,
            min_text_length=min_text_length,
            video_list=video_list,
        )
    if not transcripts:
        print("  No transcripts found")
        return

    # Build transcript_map to enrich output
    transcript_map = {t["video_id"]: t for t in transcripts}

    # Statistics
    total = len(transcripts)
    # Parse model list for random rotation
    model_list = [m.strip() for m in model.split(",") if m.strip()]

    total_qa = 0
    results = []
    start_time = time.time()

    # Count existing QA if target_questions is set (include already-generated)
    if target_questions > 0 and skip_existing:
        for _t in transcripts:
            _vid = _safe_dirname(_t["video_id"])
            _qa_path = os.path.join(output_dir, category, _vid, f"{_vid}_qa.json")
            if not os.path.exists(_qa_path):
                _qa_path = os.path.join(output_dir, category, _vid, f"{_vid}_qa_final.json")
            if os.path.exists(_qa_path):
                _existing = load_json(_qa_path)
                if _existing:
                    _nq = len(_existing.get("questions", []))
                    total_qa += _nq
                    results.append(_existing)
        if total_qa > 0:
            print(f"  📊 Existing QA count: {total_qa} (target: {target_questions})")
        if total_qa >= target_questions:
            print(f"  ✅ Target reached ({total_qa} >= {target_questions}), skipping category")
            return

    # Background thread pool for Phase F (FunASR transcription)
    funasr_workers = 4
    funasr_executor = ThreadPoolExecutor(max_workers=funasr_workers, thread_name_prefix="funasr")
    funasr_futures = []

    # Background thread pool for Phase C/D/E (API-bound, runs while GPU does next video's Phase B)
    cde_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="cde")
    cde_futures: list[tuple[str, "Future"]] = []
    _qa_lock = Lock()  # protects total_qa, results

    def _run_cde_phases(
        _transcript, _desc_data, _clip_data, _vid_out_dir, _safe_vid_id,
        _client_pool, _category, _skip_existing, _vision_mode, _qa_per_video,
        _video_dir, _output_dir, _funasr_python, _funasr_device,
        _phases_to_run, _transcript_map,
    ):
        """Background worker: Phase C → D → E → F for one video."""
        nonlocal total_qa, results
        _client = _client_pool.get()
        try:
            # Phase C
            qa_raw = None
            qa_matched = None
            if "generate" in _phases_to_run and _desc_data:
                effective_qa = _qa_per_video
                vid_dur = (_clip_data or {}).get("video_duration", 0)
                if vid_dur > 1800:
                    extra_q = math.ceil((vid_dur - 1800) / 360)
                    effective_qa = _qa_per_video + extra_q
                    print(f"  [BG] 📊 {_safe_vid_id[:30]}.. {vid_dur:.0f}s → {effective_qa}Q")

                if vid_dur > 1800:
                    qa_raw = phase_c_generate_qa_segmented(
                        _transcript, _desc_data, _client, _category,
                        _vid_out_dir, _skip_existing, effective_qa,
                    )
                    if qa_raw:
                        qa_matched = phase_c_match_clips_narrowed(
                            _transcript, qa_raw, _desc_data, _client, _category,
                            _vid_out_dir, _skip_existing,
                        )
                else:
                    qa_raw = phase_c_generate_qa(
                        _transcript, _desc_data, _client, _category,
                        _vid_out_dir, _skip_existing, effective_qa,
                    )
                    if qa_raw:
                        qa_matched = phase_c_match_clips(
                            _transcript, qa_raw, _desc_data, _client, _category,
                            _vid_out_dir, _skip_existing,
                        )

            # Phase D
            qa_final = None
            if "distract" in _phases_to_run:
                if not qa_matched:
                    qa_candidate = load_json(os.path.join(_vid_out_dir, f"{_safe_vid_id}_qa_matched.json"))
                    if _mode_matches(qa_candidate, _vision_mode, field="caption_mode"):
                        qa_matched = qa_candidate
                if not qa_matched:
                    qa_candidate = load_json(os.path.join(_vid_out_dir, f"{_safe_vid_id}_qa_raw.json"))
                    if _mode_matches(qa_candidate, _vision_mode, field="caption_mode"):
                        qa_raw = qa_candidate
                    if qa_raw and _desc_data:
                        qa_matched = phase_c_match_clips(
                            _transcript, qa_raw, _desc_data, _client, _category,
                            _vid_out_dir, _skip_existing,
                        )
                if qa_matched:
                    qa_final = phase_d_distractors(
                        _transcript, qa_matched, _client, _category,
                        _vid_out_dir, _skip_existing,
                    )

            # Phase E
            if "extract" in _phases_to_run:
                if not qa_final:
                    qa_final_candidate = load_json(os.path.join(_vid_out_dir, f"{_safe_vid_id}_qa_final.json"))
                    if _mode_matches(qa_final_candidate, _vision_mode, field="caption_mode"):
                        qa_final = qa_final_candidate
                if not _clip_data:
                    _clip_data = load_json(os.path.join(_vid_out_dir, f"{_safe_vid_id}_clips.json"))
                if qa_final and _clip_data:
                    phase_e_extract(
                        _transcript, _clip_data, qa_final,
                        _video_dir, _output_dir, _category, _skip_existing,
                    )

            # Phase F
            if "transcribe" in _phases_to_run and _funasr_python:
                if not qa_final:
                    qa_final = load_json(os.path.join(_vid_out_dir, f"{_safe_vid_id}_qa.json"))
                    if not qa_final:
                        qa_final_candidate = load_json(os.path.join(_vid_out_dir, f"{_safe_vid_id}_qa_final.json"))
                        if _mode_matches(qa_final_candidate, _vision_mode, field="caption_mode"):
                            qa_final = qa_final_candidate
                if qa_final:
                    import copy as _copy
                    fut = funasr_executor.submit(
                        _funasr_task,
                        _copy.deepcopy(qa_final), _output_dir, _category,
                        _skip_existing, _funasr_python, _funasr_device, _vid_out_dir,
                    )
                    funasr_futures.append((_transcript["video_id"], fut))

            # Update stats (thread-safe)
            if qa_final:
                n_q = len(qa_final.get("questions", []))
                with _qa_lock:
                    total_qa += n_q
                    results.append(qa_final)
                    _write_benchmark_summary(results, _output_dir, _category, _transcript_map)
                    write_benchmark_all(_output_dir)
                print(f"  [BG] ✅ {_safe_vid_id[:40]}.. +{n_q}Q (total={total_qa})")

        except Exception as e:
            print(f"  [BG] ❌ {_safe_vid_id[:40]}.. CDE failed: {e}")
            traceback.print_exc()

    def _funasr_task(qa_data, out_dir, cat, skip_ex, f_python, f_device, vid_out):
        """Background FunASR task: transcribe clips and update benchmark."""
        try:
            phase_f_transcribe_clips(
                qa_data, out_dir, cat, skip_ex,
                funasr_python=f_python,
                funasr_device=f_device,
            )
        except Exception as e:
            print(f"  ⚠️  Background FunASR failed for {qa_data.get('video_id', '?')}: {e}")

    for ti, transcript in enumerate(transcripts):
        video_id = transcript["video_id"]

        # Per-video model rotation: random pick from model_list
        if len(model_list) > 1:
            chosen_model = random.choice(model_list)
            for c in all_clients:
                c.model = chosen_model
            print(f"\n--- [{ti+1}/{total}] {video_id[:60]} (model={chosen_model}) ---")
        else:
            chosen_model = model_list[0] if model_list else model
            print(f"\n--- [{ti+1}/{total}] {video_id[:60]} ---")

        # Persistent output directory per video: all intermediate results are stored here
        safe_vid_id = _safe_dirname(video_id)
        vid_out_dir = os.path.join(output_dir, category, safe_vid_id)
        os.makedirs(vid_out_dir, exist_ok=True)

        try:
            # === GPU-bound: Phase A + B (main thread, keeps GPU busy) ===

            # Phase A: Segmentation
            clip_data = None
            if "segment" in phases_to_run or any(p in phases_to_run for p in ["describe", "extract"]):
                clip_data = phase_a_segment(
                    transcript, video_dir, vid_out_dir, clip_duration, skip_existing,
                    video_mapping=video_mapping,
                    max_video_duration_seconds=max_video_duration_seconds,
                )
                if clip_data:
                    n_clips = len(clip_data.get("clips", []))
                    avail = "✅" if clip_data.get("video_available") else "⏭️ No video"
                    print(f"  A. Segmentation: {n_clips} clips {avail}")

                    # Skip过长的视频
                    if clip_data.get("skipped"):
                        print(f"  ⏭️  Skip: {clip_data.get('skip_reason', 'filtered')}")
                        continue
                    if n_clips > MAX_CLIPS_FOR_VIDEO:
                        print(f"  ⏭️  Skip: clip Count {n_clips} > {MAX_CLIPS_FOR_VIDEO}，Video too long")
                        continue

            # Phase B: Description (GPU-intensive Keye inference)
            desc_data = None
            if "describe" in phases_to_run:
                if not clip_data:
                    clip_data = load_json(os.path.join(vid_out_dir, f"{safe_vid_id}_clips.json"))
                if clip_data:
                    desc_data = phase_b_describe(
                        transcript, clip_data, client_pool, category,
                        vid_out_dir, skip_existing, vision_mode,
                        describe_workers,
                        keye_clients=keye_clients,
                        gemini_fallback_client=gemini_fallback_client,
                    )
                    if desc_data:
                        n_desc = len(desc_data.get("descriptions", []))
                        print(f"  B. Description: {n_desc} clip descriptions")

            # === API-bound: Phase C/D/E/F → dispatch to background thread ===
            if not desc_data:
                desc_data = load_json(os.path.join(vid_out_dir, f"{safe_vid_id}_descriptions.json"))
                if desc_data and not _mode_matches(desc_data, vision_mode):
                    desc_data = None

            needs_cde = any(p in phases_to_run for p in ["generate", "distract", "extract", "transcribe"])
            if needs_cde and (desc_data or clip_data):
                import copy as _copy
                cde_fut = cde_executor.submit(
                    _run_cde_phases,
                    _copy.deepcopy(transcript), desc_data, clip_data, vid_out_dir, safe_vid_id,
                    client_pool, category, skip_existing, vision_mode, qa_per_video,
                    video_dir, output_dir, funasr_python, funasr_device,
                    phases_to_run, transcript_map,
                )
                cde_futures.append((video_id, cde_fut))

            # Check target (approximate — background tasks update total_qa asynchronously)
            if target_questions > 0 and total_qa >= target_questions:
                print(f"\n  🎯 Target reached: {total_qa} >= {target_questions} questions. Stopping.")
                break

        except Exception as e:
            print(f"  ❌ Processing failed: {e}")
            traceback.print_exc()

    # Wait for all background CDE tasks to complete
    if cde_futures:
        print(f"\n  Waiting for {len(cde_futures)} background CDE tasks...")
        for vid, fut in cde_futures:
            try:
                fut.result(timeout=1800)
            except Exception as e:
                print(f"  ⚠️  CDE task for {vid[:40]} failed: {e}")
        cde_executor.shutdown(wait=False)
        print(f"  All CDE tasks completed.")

    # Wait for all background FunASR tasks to complete
    if funasr_futures:
        print(f"\n  Waiting for {len(funasr_futures)} background FunASR tasks...")
        for vid, fut in funasr_futures:
            try:
                fut.result(timeout=600)
            except Exception as e:
                print(f"  ⚠️  FunASR task for {vid[:40]} failed: {e}")
        funasr_executor.shutdown(wait=False)
        print(f"  All FunASR tasks completed.")

    # Final summary
    elapsed = time.time() - start_time
    print(f"\n{'='*70}")
    print(f"  流水线Completed")
    print(f"  Processing video: {total}")
    print(f"  Generate QA: {total_qa}")
    print(f"  Elapsed time: {elapsed:.1f}s")
    print(f"{'='*70}")


def _write_benchmark_summary(
    results: list[dict],
    output_dir: str,
    category: str,
    transcript_map: dict[str, dict] | None = None,
):
    """
    Aggregate ALL QA results for a category into benchmark_{category}.json

    Scans the output directory for all {video_id}_qa_final.json files,
    so the benchmark always reflects the full state (not just the current run).
    """
    all_entries = []
    entry_id = 0

    # Scan all qa_final.json in the category directory
    cat_dir = os.path.join(output_dir, category)
    seen_videos = set()
    qa_finals = []

    if os.path.isdir(cat_dir):
        for vid_dir in sorted(os.listdir(cat_dir)):
            vid_path = os.path.join(cat_dir, vid_dir)
            if not os.path.isdir(vid_path):
                continue
            qa_final_path = os.path.join(vid_path, f"{vid_dir}_qa_final.json")
            if os.path.exists(qa_final_path):
                try:
                    qa_final = load_json(qa_final_path)
                    if qa_final and qa_final.get("video_id") not in seen_videos:
                        seen_videos.add(qa_final["video_id"])
                        qa_finals.append(qa_final)
                except:
                    pass

    for qa_final in qa_finals:
        video_id = qa_final.get("video_id", "")
        cat = qa_final.get("category", category)
        caption_mode = qa_final.get("caption_mode", "api")
        qa_model = qa_final.get("qa_model", "")
        questions = qa_final.get("questions", [])

        # 查找Original视频信息
        t_info = (transcript_map or {}).get(video_id, {})

        for q in questions:
            entry = {
                "id": entry_id,
                "video_id": video_id,
                "video": q.get("video_clip", ""),
                "category": cat,
                "caption_mode": caption_mode,
                "qa_model": qa_model,
                "sub_domain": q.get("sub_domain", ""),
                "question_type": q.get("question_type", "single_select"),
                "num_options": q.get("num_options", 4),
                "question": q.get("question", ""),
                "options": q.get("options", {}),
                "correct_answer": q.get("correct_answer", ""),
                "difficulty": q.get("difficulty", ""),
                "clip_nums": q.get("relevant_clips", []),
                "misconception_types": q.get("misconception_types", {}),
            }
            # Enrich output: Original视频信息和完整转录
            if t_info:
                entry["original_video_info"] = {
                    "original_video_id": t_info.get("original_video_id", ""),
                    "source": t_info.get("source", ""),
                    "video_path": t_info.get("video_path", ""),
                }
                entry["full_transcript"] = t_info.get("text", "")

            all_entries.append(entry)
            entry_id += 1

    summary_path = os.path.join(output_dir, f"benchmark_{category}.json")
    save_json(all_entries, summary_path)
    print(f"\n  Summary: {summary_path} ({len(all_entries)} entries)")

    # Statistics report
    stats = {
        "category": category,
        "total_entries": len(all_entries),
        "total_videos": len(results),
        "difficulty_distribution": {},
        "sub_domain_distribution": {},
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    for e in all_entries:
        d = e.get("difficulty", "unknown")
        stats["difficulty_distribution"][d] = stats["difficulty_distribution"].get(d, 0) + 1
        s = e.get("sub_domain", "unknown")
        stats["sub_domain_distribution"][s] = stats["sub_domain_distribution"].get(s, 0) + 1

    stats_path = os.path.join(output_dir, f"stats_{category}.json")
    save_json(stats, stats_path)

    return all_entries


def write_benchmark_all(output_dir: str):
    """
    Merge all benchmark_{category}.json to benchmark_all.json
    """
    all_entries = []
    for cat in get_all_categories():
        cat_path = os.path.join(output_dir, f"benchmark_{cat}.json")
        if os.path.exists(cat_path) and os.path.getsize(cat_path) > 0:
            data = load_json(cat_path)
            if isinstance(data, list):
                all_entries.extend(data)

    if not all_entries:
        return

    # Renumber
    for i, entry in enumerate(all_entries):
        entry["id"] = i

    all_path = os.path.join(output_dir, "benchmark_all.json")
    save_json(all_entries, all_path)
    print(f"\n  Combined: {all_path} ({len(all_entries)} entries)")


# ==============================================================================
# CLI
# ==============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="QA Benchmark Generate流水线",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example:
  # 完整流水线（所有Category）
  python -m src.qa --category cinematic_arts --phase all

  # 仅Generate QA（Skip视频处理）
  python -m src.qa --category cinematic_arts --phase describe,generate,distract

  # 从干扰项Phase继续（假设 QA 已Generate）
  python -m src.qa --category game_arts --phase distract

  # 指定视频目录和Model
  python -m src.qa --category cinematic_arts --video-dir /Volumes/Fan_Storage/research/audiovisual_bench --model gemini-3.1-flash-lite-preview --phase all
        """,
    )

    parser.add_argument(
        "--category", type=str, default=None,
        choices=get_all_categories() + [None],
        help="Category（不指定则处理所有Category）",
    )
    parser.add_argument(
        "--phase", type=str, default="all",
        help="执行Phase: all / segment / describe / generate / distract / extract（Supports comma-separated multiple)",
    )
    parser.add_argument(
        "--model", type=str, default="gemini-3.1-flash-lite-preview",
        help="LLM Model名称（默认 gemini-3.1-flash-lite-preview）",
    )
    parser.add_argument(
        "--transcript-dir", type=str, default=DEFAULT_TRANSCRIPT_DIR,
        help="Transcript files directory",
    )
    parser.add_argument(
        "--video-dir", type=str, default=DEFAULT_VIDEO_DIR,
        help="Root directory for video files",
    )
    parser.add_argument(
        "--output-dir", type=str, default=DEFAULT_OUTPUT_DIR,
        help="QA Output directory",
    )
    parser.add_argument(
        "--max-videos", type=int, default=0,
        help="最大Processing video数（0=All）",
    )
    parser.add_argument(
        "--min-text-length", type=int, default=2000,
        help="转录文本最小长度（字符），过短的将被Skip（默认 2000）",
    )
    parser.add_argument(
        "--max-video-duration-seconds", type=float, default=1800.0,
        help="跳过超过该时长的视频（秒），默认 1800 = 30 分钟",
    )
    parser.add_argument(
        "--target-questions", type=int, default=0,
        help="达到该题目数量后停止当前 category（0=不限制）",
    )
    parser.add_argument(
        "--qa-per-video", type=int, default=5,
        help="每个视频Generate的 QA Count",
    )
    parser.add_argument(
        "--clip-duration", type=float, default=5.0,
        help="Duration per clip (seconds)",
    )
    parser.add_argument(
        "--describe-workers", type=int, default=100,
        help="视觉DescriptionConcurrency数",
    )
    parser.add_argument(
        "--per-key-concurrency", type=int, default=20,
        help="每个 API key 的Concurrency上限（默认 20）",
    )
    parser.add_argument(
        "--skip-existing", action="store_true", default=True,
        help="Skip已存在的中间结果（默认开启）",
    )
    parser.add_argument(
        "--no-skip-existing", dest="skip_existing", action="store_false",
        help="强制重新Generate所有中间结果",
    )
    parser.add_argument(
        "--vision-mode", type=str, default="api",
        choices=["api", "keye", "api+keye", "local", "text-only"],
        help="视觉DescriptionMode: api（纯 API caption）/ keye（纯 Keye caption）/ text-only（仅 transcript）",
    )
    parser.add_argument(
        "--keye-model-dir", type=str, default=str(DEFAULT_KEYE_MODEL_DIR),
        help="Keye 模型目录（vision-mode=keye 时使用）",
    )
    parser.add_argument(
        "--keye-site-packages", type=str, default=str(DEFAULT_KEYE_SITE_PACKAGES),
        help="Keye conda env 的 site-packages 路径（vision-mode=keye 时使用）",
    )
    parser.add_argument(
        "--keye-max-concurrency", type=int, default=1,
        help="Keye 本地推理并发上限（默认 1，避免 GPU 争用）",
    )
    parser.add_argument(
        "--keye-clip-fps", type=float, default=1.0,
        help="Keye 读取临时 clip 时的视频采样 fps",
    )
    parser.add_argument(
        "--keye-clip-max-frames", type=int, default=16,
        help="Keye 每个 clip 最多采样多少帧",
    )
    parser.add_argument(
        "--keye-max-new-tokens", type=int, default=256,
        help="Keye 每个 clip 的最大生成 token 数",
    )
    parser.add_argument(
        "--keye-no-flash-attn", action="store_true",
        help="禁用 Keye 的 flash_attention_2",
    )
    parser.add_argument(
        "--keye-backend", type=str, default="hf",
        choices=["hf", "vllm"],
        help="Keye 推理后端：hf / vllm",
    )
    parser.add_argument(
        "--keye-max-batch-size", type=int, default=4,
        help="Keye 批处理上限，用于提高 GPU 利用率",
    )
    parser.add_argument(
        "--keye-batch-wait-ms", type=int, default=30,
        help="Keye 批处理聚合等待毫秒数",
    )
    parser.add_argument(
        "--env-path", type=str, default=".env",
        help=".env File path",
    )
    parser.add_argument(
        "--key-name", type=str, default="my-cc-key",
        help=".env API key name in",
    )
    parser.add_argument(
        "--test-api", action="store_true",
        help="Only test API connection",
    )
    parser.add_argument(
        "--video-list", type=str, default=None,
        help="JSON File path，指定要处理的 video ID 列表（qa_selection.json）",
    )
    parser.add_argument(
        "--benchmark-mode", action="store_true", default=False,
        help="使用 benchmark 嵌套目录结构Load转录（{category}/{video_id}/{video_id}_transcript.json）",
    )
    parser.add_argument(
        "--extra-keys", type=str, default=None,
        help="额外的 API key（逗号分隔），与主 key 一起 round-robin 使用以提高Concurrency",
    )
    parser.add_argument(
        "--funasr-python", type=str, default="",
        help="Python interpreter path for the FunASR venv (enables Phase F clip transcription)",
    )
    parser.add_argument(
        "--funasr-device", type=str, default="auto",
        help="Device for FunASR inference (default cuda:0)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.vision_mode in {"local", "api+keye"}:
        print(f"  Note: --vision-mode {args.vision_mode} 已映射为 keye")
        args.vision_mode = "keye"

    if args.test_api:
        client = create_client(
            model=args.model,
            env_path=args.env_path,
            key_name=args.key_name,
        )
        print("=== Text call test ===")
        client.test_connection()
        print("\n=== Vision call test ===")
        client.test_vision()
        return

    # Load video list (如果指定)
    video_list = None
    if args.video_list:
        with open(args.video_list, "r", encoding="utf-8") as f:
            vl_data = json.load(f)
        # Supports two formats: {"categories": {"cat": [ids]}} or {"videos": [{"video_id": ...}]}
        if "categories" in vl_data:
            video_list = {}
            for cat, ids in vl_data["categories"].items():
                video_list[cat] = ids
        elif "videos" in vl_data:
            video_list = {}
            for v in vl_data["videos"]:
                cat = v.get("category", "")
                if cat not in video_list:
                    video_list[cat] = []
                video_list[cat].append(v["video_id"])

    # Parse additional API keys
    extra_keys = None
    if args.extra_keys:
        extra_keys = [k.strip() for k in args.extra_keys.split(",") if k.strip()]

    categories = [args.category] if args.category else get_all_categories()

    for cat in categories:
        cat_video_list = None
        if video_list and cat in video_list:
            cat_video_list = video_list[cat]
        elif video_list:
            continue  # 该Category不在 video_list 中

        run_pipeline(
            category=cat,
            phase=args.phase,
            model=args.model,
            transcript_dir=args.transcript_dir,
            video_dir=args.video_dir,
            output_dir=args.output_dir,
            max_videos=args.max_videos,
            qa_per_video=args.qa_per_video,
            clip_duration=args.clip_duration,
            describe_workers=args.describe_workers,
            skip_existing=args.skip_existing,
            vision_mode=args.vision_mode,
            env_path=args.env_path,
            key_name=args.key_name,
            per_key_concurrency=args.per_key_concurrency,
            min_text_length=args.min_text_length,
            max_video_duration_seconds=args.max_video_duration_seconds,
            video_list=cat_video_list,
            benchmark_mode=args.benchmark_mode,
            extra_api_keys=extra_keys,
            keye_model_dir=args.keye_model_dir,
            keye_site_packages=args.keye_site_packages,
            keye_max_concurrency=args.keye_max_concurrency,
            keye_clip_fps=args.keye_clip_fps,
            keye_clip_max_frames=args.keye_clip_max_frames,
            keye_max_new_tokens=args.keye_max_new_tokens,
            keye_no_flash_attn=args.keye_no_flash_attn,
            keye_backend=args.keye_backend,
            keye_max_batch_size=args.keye_max_batch_size,
            keye_batch_wait_ms=args.keye_batch_wait_ms,
            funasr_python=args.funasr_python,
            funasr_device=args.funasr_device,
            target_questions=args.target_questions,
        )


if __name__ == "__main__":
    main()
