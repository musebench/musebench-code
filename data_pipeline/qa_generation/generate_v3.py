#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
V3 QA Generation Pipeline — Intent-Understanding from Transcriptions

"Find the answer first, then craft the question."

Reads Whisper transcripts from data/whisper_full/transcripts/{category}/,
generates QA items through 5 stages:
  1. Segment Selection   — identify examinable passages
  2. Answer Extraction   — distill GT answers
  3. Clip Extraction     — ffmpeg clips + unique IDs
  4. Question Generation — reverse-engineer from GT
  5. Hardening + Distractors

Supports 100+ thread parallelism with multi-key round-robin API access.

Usage:
  # Quick test
  python -m src.qa.generate_v3 --category cinematic_arts --max-questions 10

  # Full-scale production (100+ threads, multi-key)
  python -m src.qa.generate_v3 --category cinematic_arts \\
    --extra-keys "sk-key2,sk-key3,sk-key4,..." \\
    --workers 120
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import cycle
from pathlib import Path
from threading import Lock, local as thread_local
from typing import Optional

from src.qa.llm_client import QALLMClient
from src.qa.config_v3 import (
    CATEGORY_SHORT, INTENT_TYPES, ANSWER_DEPTHS, MODELS, JUDGE_MODEL,
    build_stage1_prompt, build_stage2_prompt,
    build_stage4_prompt, build_stage5a_prompt, build_stage5b_prompt,
    build_stage6_prompt,
)


# ==============================================================================
# Helpers
# ==============================================================================

_write_lock = Lock()


def save_json(data, path: str):
    """Thread-safe JSON write via atomic rename."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def load_json(path: str):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def video_hash8(filename: str) -> str:
    """SHA-256 of filename, first 8 hex chars."""
    return hashlib.sha256(filename.encode("utf-8")).hexdigest()[:8]


def make_id(category: str, video_filename: str, question_index: int, variant_index: int = 0) -> str:
    short = CATEGORY_SHORT.get(category, "unk")
    h = video_hash8(video_filename)
    base = f"{short}_{h}_{question_index:02d}"
    if variant_index > 0:
        return f"{base}_v{variant_index:02d}"
    return base


def format_transcript_with_timestamps(chunks: list) -> str:
    """Format Whisper chunks as timestamped text for LLM input."""
    lines = []
    for c in chunks:
        ts = c.get("timestamp", [0, 0])
        start, end = ts[0], ts[1]
        text = c.get("text", "").strip()
        if text:
            lines.append(f"[{start:.1f}s - {end:.1f}s] {text}")
    return "\n".join(lines)


# ==============================================================================
# Question type assignment (deterministic)
# ==============================================================================

SINGLE_OPTIONS = [4, 5, 6, 7, 8]
MULTI_COMBOS = [(4, 1), (4, 2), (4, 3), (5, 1), (5, 2), (5, 3), (6, 1), (6, 2), (6, 3)]


def assign_question_type(global_index: int) -> dict:
    """Deterministically assign question type based on global index."""
    if global_index % 2 == 0:
        opt_idx = (global_index // 2) % len(SINGLE_OPTIONS)
        return {
            "question_type": "single_select",
            "num_options": SINGLE_OPTIONS[opt_idx],
            "num_correct": 1,
        }
    else:
        combo_idx = (global_index // 2) % len(MULTI_COMBOS)
        num_opts, num_correct = MULTI_COMBOS[combo_idx]
        return {
            "question_type": "multi_select",
            "num_options": num_opts,
            "num_correct": num_correct,
        }


# ==============================================================================
# Model Pool — multi-key round-robin
# ==============================================================================

class ModelPool:
    """Thread-safe round-robin pool of LLM clients across multiple API keys."""

    def __init__(self, clients: list):
        """clients: list of (name, QALLMClient) tuples."""
        self._items = clients
        self._idx = 0
        self._lock = Lock()

    def pick(self) -> tuple:
        """Thread-safe round-robin pick."""
        with self._lock:
            item = self._items[self._idx % len(self._items)]
            self._idx += 1
            return item

    def __len__(self):
        return len(self._items)


def build_model_pool(
    model_names: list,
    api_keys: list,
    base_url: str = "https://api.gpt.ge",
) -> ModelPool:
    """
    Build pool: each (model, key) pair = one client.
    With 2 models × 9 keys = 18 clients for round-robin.
    """
    clients = []
    for key in api_keys:
        for name in model_names:
            client = QALLMClient(
                api_key=key,
                base_url=base_url,
                model=name,
                temperature=0.4,
                max_retries=3,
                retry_delay=2.0,
                timeout=90,
            )
            clients.append((name, client))
    # Shuffle so consecutive picks spread across keys
    random.shuffle(clients)
    print(f"  Model pool: {len(clients)} clients ({len(model_names)} models × {len(api_keys)} keys)")
    return ModelPool(clients)


# ==============================================================================
# Stage 1: Segment Selection
# ==============================================================================

STAGE1_CHUNK_CHARS = 4000


def _split_transcript_chunks(chunks: list, max_chars: int = STAGE1_CHUNK_CHARS) -> list:
    groups = []
    current_group = []
    current_len = 0
    for c in chunks:
        ts = c.get("timestamp", [0, 0])
        text = c.get("text", "").strip()
        if not text:
            continue
        line = f"[{ts[0]:.1f}s - {ts[1]:.1f}s] {text}\n"
        line_len = len(line)
        if current_len + line_len > max_chars and current_group:
            groups.append(current_group)
            current_group = []
            current_len = 0
        current_group.append(c)
        current_len += line_len
    if current_group:
        groups.append(current_group)
    return groups


def stage1_select_segments(
    transcript_data: dict,
    category: str,
    pool: ModelPool,
) -> list:
    chunks = transcript_data.get("chunks", [])
    if not chunks:
        return []

    chunk_groups = _split_transcript_chunks(chunks, STAGE1_CHUNK_CHARS)
    print(f"    [Stage1] {len(chunks)} whisper chunks → {len(chunk_groups)} LLM calls")

    all_valid = []
    for gi, group in enumerate(chunk_groups):
        transcript_text = format_transcript_with_timestamps(group)
        sys_prompt, usr_prompt = build_stage1_prompt(category, transcript_text)
        model_name, client = pool.pick()

        print(f"    [Stage1] Call {gi+1}/{len(chunk_groups)} ({model_name}, {len(transcript_text)} chars)...")
        try:
            result = client.call_text_json(sys_prompt, usr_prompt)
        except Exception as e:
            print(f"    [Stage1] Call {gi+1} failed: {e}")
            continue

        if isinstance(result, dict) and "_parse_error" in result:
            print(f"    [Stage1] Parse error in call {gi+1}")
            continue

        if isinstance(result, list):
            segments = result
        elif isinstance(result, dict):
            segments = result.get("segments", result.get("items", []))
        else:
            segments = []

        for seg in segments:
            if not isinstance(seg, dict):
                continue
            if "start_time" in seg and "end_time" in seg and "transcript_segment" in seg:
                all_valid.append({
                    "start_time": float(seg["start_time"]),
                    "end_time": float(seg["end_time"]),
                    "transcript_segment": str(seg["transcript_segment"]),
                    "reason": str(seg.get("reason", "")),
                    "intent_type": str(seg.get("intent_type", "causal_analysis")),
                    "stage1_model": model_name,
                })

    print(f"    [Stage1] Total selected: {len(all_valid)} segments")
    return all_valid


# ==============================================================================
# Stage 2: Answer Extraction
# ==============================================================================

def stage2_extract_answer(
    segment: dict,
    category: str,
    pool: ModelPool,
) -> dict:
    sys_prompt, usr_prompt = build_stage2_prompt(
        category=category,
        start_time=segment["start_time"],
        end_time=segment["end_time"],
        transcript_segment=segment["transcript_segment"],
        reason=segment["reason"],
        intent_type=segment["intent_type"],
    )

    model_name, client = pool.pick()
    result = client.call_text_json(sys_prompt, usr_prompt)

    if isinstance(result, dict) and "_parse_error" in result:
        return None

    answer = result.get("answer", "")
    depth = result.get("answer_depth", "analytical")
    if depth == "surface":
        return None

    return {
        **segment,
        "answer": str(answer),
        "core_intent": str(result.get("core_intent", "")),
        "requires_visual": bool(result.get("requires_visual", True)),
        "answer_depth": str(depth),
        "stage2_model": model_name,
    }


# ==============================================================================
# Stage 3: Clip Extraction + ID Assignment
# ==============================================================================

def stage3_clip_and_assign(
    answer_data: dict,
    category: str,
    video_filename: str,
    video_path: str,
    question_index: int,
    output_dir: str,
    variant_index: int = 0,
) -> dict:
    qa_id = make_id(category, video_filename, question_index, variant_index)
    clips_dir = os.path.join(output_dir, category, "clips")
    os.makedirs(clips_dir, exist_ok=True)

    clip_file = os.path.join(clips_dir, f"{qa_id}.mp4")

    start = max(0, answer_data["start_time"] - 2)
    end = answer_data["end_time"] + 2
    duration = end - start

    if not os.path.exists(clip_file) and os.path.isfile(video_path):
        # Fast path: stream copy with input seek. If the resulting file is empty
        # or ffmpeg fails, fall back to ultrafast transcode.
        try:
            subprocess.run(
                [
                    "ffmpeg", "-v", "quiet", "-y",
                    "-ss", str(start),
                    "-i", video_path,
                    "-t", str(duration),
                    "-c", "copy",
                    clip_file,
                ],
                check=True, timeout=30,
            )
        except Exception:
            pass

        if not (os.path.isfile(clip_file) and os.path.getsize(clip_file) > 0):
            try:
                subprocess.run(
                    [
                        "ffmpeg", "-v", "quiet", "-y",
                        "-ss", str(start),
                        "-i", video_path,
                        "-t", str(duration),
                        "-c:v", "libx264", "-preset", "ultrafast",
                        "-c:a", "aac",
                        clip_file,
                    ],
                    check=True, timeout=90,
                )
            except Exception as e:
                print(f"    [Stage3] ffmpeg failed for {qa_id}: {e}")

    clip_ok = os.path.isfile(clip_file) and os.path.getsize(clip_file) > 0

    return {
        **answer_data,
        "id": qa_id,
        "source_video": video_filename,
        "video_path": video_path,
        "clip_file": f"{qa_id}.mp4",
        "clip_start_time": round(start, 2),
        "clip_end_time": round(end, 2),
        "duration": round(duration, 2),
        "category": category,
        "question_index": question_index,
        "variant_index": variant_index,
        "clip_extraction_ok": clip_ok,
    }


# ==============================================================================
# Stage 4: Question Generation from GT
# ==============================================================================

def stage4_generate_question(
    metadata: dict,
    q_type_info: dict,
    category: str,
    pool: ModelPool,
) -> dict:
    sys_prompt, usr_prompt = build_stage4_prompt(
        category=category,
        question_type=q_type_info["question_type"],
        num_options=q_type_info["num_options"],
        num_correct=q_type_info["num_correct"],
        answer=metadata["answer"],
        core_intent=metadata["core_intent"],
        transcript_segment=metadata["transcript_segment"],
        start_time=metadata["start_time"],
        end_time=metadata["end_time"],
    )

    model_name, client = pool.pick()
    result = client.call_text_json(sys_prompt, usr_prompt)

    if isinstance(result, dict) and "_parse_error" in result:
        return None

    return {
        **metadata,
        **q_type_info,
        "question": str(result.get("question", "")),
        "correct_answer": str(result.get("correct_answer", metadata["answer"])),
        "correct_answers": result.get("correct_answers", []),
        "difficulty": str(result.get("difficulty", "advanced")),
        "stage4_reasoning": str(result.get("reasoning", "")),
        "stage4_model": model_name,
    }


# ==============================================================================
# Stage 5a: Hardening
# ==============================================================================

def stage5a_harden(qa_data: dict, pool: ModelPool) -> dict:
    correct = qa_data.get("correct_answer", "")
    if qa_data["question_type"] == "multi_select" and qa_data.get("correct_answers"):
        correct = "\n".join(qa_data["correct_answers"])

    sys_prompt, usr_prompt = build_stage5a_prompt(
        question=qa_data["question"],
        question_type=qa_data["question_type"],
        correct_answer=correct,
        transcript_segment=qa_data["transcript_segment"],
    )

    model_name, client = pool.pick()
    result = client.call_text_json(sys_prompt, usr_prompt)

    if isinstance(result, dict) and "_parse_error" in result:
        return {**qa_data, "stage5a_model": "none", "stage5a_difficulty_change": "hardening failed"}

    return {
        **qa_data,
        "question": str(result.get("question", qa_data["question"])),
        "correct_answer": str(result.get("correct_answer", qa_data["correct_answer"])),
        "stage5a_difficulty_change": str(result.get("difficulty_change", "")),
        "stage5a_model": model_name,
    }


# ==============================================================================
# Stage 5b: Distractor Generation
# ==============================================================================

def stage5b_distractors(qa_data: dict, pool: ModelPool) -> dict:
    num_distractors = qa_data["num_options"] - qa_data["num_correct"]

    correct = qa_data.get("correct_answer", "")
    if qa_data["question_type"] == "multi_select" and qa_data.get("correct_answers"):
        correct = "\n".join(qa_data["correct_answers"])

    sys_prompt, usr_prompt = build_stage5b_prompt(
        question=qa_data["question"],
        question_type=qa_data["question_type"],
        correct_answer=correct,
        transcript_segment=qa_data["transcript_segment"],
        core_intent=qa_data["core_intent"],
        num_distractors=num_distractors,
    )

    model_name, client = pool.pick()
    result = client.call_text_json(sys_prompt, usr_prompt)

    if isinstance(result, dict) and "_parse_error" in result:
        return None

    options = result.get("options", [])
    correct_label = result.get("correct_label", "")
    correct_labels = result.get("correct_labels", [])

    if not options or len(options) < qa_data["num_options"]:
        return None

    options = options[:qa_data["num_options"]]
    strategies = [o.get("strategy", "") for o in options if not o.get("is_correct", False)]
    clean_options = [{"label": str(o.get("label", "")), "text": str(o.get("text", ""))} for o in options]

    return {
        **qa_data,
        "options": clean_options,
        "correct_label": str(correct_label) if qa_data["question_type"] == "single_select" else "",
        "correct_labels": correct_labels if qa_data["question_type"] == "multi_select" else [],
        "stage5b_strategies": strategies,
        "stage5b_model": model_name,
        "difficulty": "advanced",
    }


# ==============================================================================
# Stage 6: Vision-Text Alignment Judge
# ==============================================================================

def _extract_frames(clip_path: str, n_frames: int = 6) -> list:
    """Extract N evenly-spaced frames from a video clip as base64 PNGs."""
    import base64
    import tempfile

    if not os.path.isfile(clip_path):
        return []

    # Get duration
    try:
        probe = subprocess.run(
            ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", clip_path],
            capture_output=True, text=True, timeout=30,
        )
        duration = float(probe.stdout.strip())
    except Exception:
        duration = 30.0

    if duration <= 0:
        return []

    frames = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for i in range(n_frames):
            t = duration * (i + 0.5) / n_frames
            out_path = os.path.join(tmpdir, f"frame_{i}.png")
            try:
                subprocess.run(
                    ["ffmpeg", "-v", "quiet", "-y",
                     "-ss", str(t), "-i", clip_path,
                     "-frames:v", "1", "-q:v", "3",
                     out_path],
                    check=True, timeout=30,
                )
                if os.path.isfile(out_path) and os.path.getsize(out_path) > 0:
                    with open(out_path, "rb") as f:
                        frames.append(base64.b64encode(f.read()).decode("ascii"))
            except Exception:
                continue

    return frames


def stage6_judge_alignment(
    qa_data: dict,
    clip_path: str,
    judge_client: QALLMClient,
) -> dict:
    """
    Judge if video content matches the question (Stage 6).
    Adds 'text_vision_align' field: 'aligned' or 'text_only_lecture'.
    """
    frames = _extract_frames(clip_path, n_frames=6)
    if not frames:
        return {**qa_data, "text_vision_align": "unknown", "stage6_reason": "no frames extracted"}

    sys_prompt, usr_prompt = build_stage6_prompt(
        question=qa_data.get("question", ""),
        category=qa_data.get("category", ""),
        core_intent=qa_data.get("core_intent", ""),
    )

    try:
        result = judge_client.call_vision_json(sys_prompt, usr_prompt, frames, detail="low")
    except Exception as e:
        return {**qa_data, "text_vision_align": "unknown", "stage6_reason": f"API error: {e}"}

    if isinstance(result, dict) and "_parse_error" in result:
        return {**qa_data, "text_vision_align": "unknown", "stage6_reason": "parse error"}

    alignment = str(result.get("alignment", "aligned"))
    if alignment not in ("aligned", "text_only_lecture"):
        alignment = "aligned"

    return {
        **qa_data,
        "text_vision_align": alignment,
        "stage6_confidence": float(result.get("confidence", 0)),
        "stage6_reason": str(result.get("reason", "")),
    }


# ==============================================================================
# Final output assembly
# ==============================================================================

def assemble_final(qa_data: dict) -> dict:
    return {
        "id": qa_data["id"],
        "source_video": qa_data.get("source_video", ""),
        "clip_file": qa_data.get("clip_file", ""),
        "start_time": qa_data.get("start_time", 0),
        "end_time": qa_data.get("end_time", 0),
        "duration": qa_data.get("duration", 0),
        "transcript_segment": qa_data.get("transcript_segment", ""),
        "question": qa_data.get("question", ""),
        "question_type": qa_data.get("question_type", ""),
        "num_options": qa_data.get("num_options", 4),
        "options": qa_data.get("options", []),
        "correct_label": qa_data.get("correct_label", ""),
        "correct_labels": qa_data.get("correct_labels", []),
        "correct_answer": qa_data.get("correct_answer", ""),
        "correct_answers": qa_data.get("correct_answers", []),
        "core_intent": qa_data.get("core_intent", ""),
        "intent_type": qa_data.get("intent_type", ""),
        "answer_depth": qa_data.get("answer_depth", ""),
        "difficulty": qa_data.get("difficulty", ""),
        "requires_visual": qa_data.get("requires_visual", True),
        "category": qa_data.get("category", ""),
        "generation_model": qa_data.get("stage4_model", ""),
        "hardening_model": qa_data.get("stage5a_model", ""),
        "distractor_model": qa_data.get("stage5b_model", ""),
        "text_vision_align": qa_data.get("text_vision_align", ""),
        "clip_extraction_ok": qa_data.get("clip_extraction_ok", False),
        "variant_index": qa_data.get("variant_index", 0),
        "pipeline_version": "v3",
        "stage_outputs": {
            "stage1_reason": qa_data.get("reason", ""),
            "stage1_model": qa_data.get("stage1_model", ""),
            "stage2_answer_depth": qa_data.get("answer_depth", ""),
            "stage2_model": qa_data.get("stage2_model", ""),
            "stage4_reasoning": qa_data.get("stage4_reasoning", ""),
            "stage5a_difficulty_change": qa_data.get("stage5a_difficulty_change", ""),
            "stage5b_strategies": qa_data.get("stage5b_strategies", []),
            "stage6_confidence": qa_data.get("stage6_confidence", 0),
            "stage6_reason": qa_data.get("stage6_reason", ""),
        },
    }


# ==============================================================================
# Collect Whisper transcripts
# ==============================================================================

def collect_transcripts(
    transcript_dir: str,
    category: str,
    max_videos: int = 0,
    priority_video_ids: set | None = None,
    only_video_ids: set | None = None,
) -> list:
    cat_dir = os.path.join(transcript_dir, category)
    if not os.path.isdir(cat_dir):
        print(f"  Transcript dir not found: {cat_dir}")
        return []

    files = sorted([f for f in os.listdir(cat_dir) if f.endswith("_whisper.json")])

    priority_video_ids = priority_video_ids or set()
    only_video_ids = only_video_ids or set()

    results = []
    for fname in files:
        path = os.path.join(cat_dir, fname)
        data = load_json(path)
        if not data or not data.get("chunks"):
            continue
        video_path = data.get("video_path", "")
        video_id = data.get("video_id", fname.replace("_whisper.json", ""))
        if only_video_ids and video_id not in only_video_ids:
            continue
        results.append((data, video_path, video_id))

    if priority_video_ids:
        results.sort(key=lambda t: (0 if t[2] in priority_video_ids else 1, t[2]))
    if max_videos > 0:
        results = results[:max_videos]

    return results


# ==============================================================================
# Process one video: Stage 1 → 2 → collect work items
# ==============================================================================

def _process_video_stages_1_2(
    transcript_data: dict,
    video_id: str,
    category: str,
    pool: ModelPool,
    all_segments: dict,
    all_answers: dict,
    segments_file: str,
    answers_file: str,
    skip_existing: bool,
    workers: int,
) -> list:
    """
    Run Stage 1 + 2 for a single video.
    Returns list of (video_id, video_path, a_idx, answer_data) work items.
    """
    video_path = transcript_data.get("video_path", transcript_data.get("video_path", ""))

    # ── Stage 1 ──
    if video_id in all_segments and skip_existing:
        segments = all_segments[video_id]
        print(f"    [Stage1] Cached {len(segments)} segments for {video_id[:50]}")
    else:
        try:
            segments = stage1_select_segments(transcript_data, category, pool)
        except Exception as e:
            print(f"    [Stage1] ERROR ({video_id[:50]}): {e}")
            return []

        # Only cache if we got results — don't cache failures
        if segments:
            with _write_lock:
                all_segments[video_id] = segments
                save_json(all_segments, segments_file)

    if not segments:
        return []

    # ── Stage 2 ──
    cached_answers = all_answers.get(video_id, [])
    if cached_answers and skip_existing:
        answers = cached_answers
        print(f"    [Stage2] Cached {len(answers)} answers for {video_id[:50]}")
    else:
        def _extract(seg):
            try:
                return stage2_extract_answer(seg, category, pool)
            except Exception:
                return None

        with ThreadPoolExecutor(max_workers=min(workers, len(segments))) as ex:
            answers = [r for r in ex.map(_extract, segments) if r]

        print(f"    [Stage2] Extracted {len(answers)} answers for {video_id[:50]}")
        if answers:
            with _write_lock:
                all_answers[video_id] = answers
                save_json(all_answers, answers_file)

    # Build work items
    return [(video_id, video_path, a_idx, ans) for a_idx, ans in enumerate(answers)]


# ==============================================================================
# Process one QA item: Stage 3 → 4 → 5a → 5b → 6
# ==============================================================================

def _process_one_qa(
    video_id: str,
    video_path: str,
    a_idx: int,
    answer_data: dict,
    category: str,
    pool: ModelPool,
    output_dir: str,
    global_q_offset: int,
    skip_existing: bool,
    judge_client: QALLMClient = None,
    variant_index: int = 0,
    require_clip: bool = True,
) -> dict:
    """Process one answer through stages 3-6. Returns final output dict or None."""
    qa_id = make_id(category, video_id, a_idx, variant_index)
    cat_dir = os.path.join(output_dir, category)
    qa_json_path = os.path.join(cat_dir, "qa", f"{qa_id}.json")

    if os.path.exists(qa_json_path) and skip_existing:
        return {"_existing": True, "id": qa_id}

    # Stage 3
    metadata = stage3_clip_and_assign(
        answer_data, category, video_id, video_path, a_idx, output_dir, variant_index,
    )
    if require_clip and not metadata.get("clip_extraction_ok"):
        print(f"    [Stage3] Required clip missing/empty, skip QA: {qa_id}")
        return None

    q_type = assign_question_type(global_q_offset + a_idx + variant_index)

    # Stage 4
    qa_data = stage4_generate_question(metadata, q_type, category, pool)
    if not qa_data:
        print(f"    [Stage4] Failed: {qa_id}")
        return None

    # Stage 5a
    try:
        qa_data = stage5a_harden(qa_data, pool)
    except Exception as e:
        print(f"    [Stage5a] ERROR {qa_id}: {e}")

    # Stage 5b
    final_qa = stage5b_distractors(qa_data, pool)
    if not final_qa:
        print(f"    [Stage5b] Failed: {qa_id}")
        return None

    # Stage 6: Vision-Text Alignment Judge
    if judge_client:
        clip_path = os.path.join(cat_dir, "clips", final_qa.get("clip_file", ""))
        try:
            final_qa = stage6_judge_alignment(final_qa, clip_path, judge_client)
        except Exception as e:
            print(f"    [Stage6] ERROR {qa_id}: {e}")
            final_qa["text_vision_align"] = "unknown"

    output = assemble_final(final_qa)
    os.makedirs(os.path.join(cat_dir, "qa"), exist_ok=True)
    save_json(output, qa_json_path)
    align_tag = f" [{output.get('text_vision_align','')}]" if output.get('text_vision_align') else ""
    print(f"    ✅ {qa_id} — {output['question_type']} ({output['num_options']} opts){align_tag}")
    return output


# ==============================================================================
# Main pipeline — dual-pool architecture
# ==============================================================================

def run_pipeline(
    category: str,
    transcript_dir: str = "data/whisper_full/transcripts",
    output_dir: str = "data/gen_qa_v3",
    api_keys: list = None,
    base_url: str = "https://api.gpt.ge",
    model_names: list = None,
    max_videos: int = 0,
    max_questions: int = 0,
    target_total: int = 0,
    skip_existing: bool = True,
    workers: int = 100,
    seed: int = 42,
    priority_video_ids: set | None = None,
    only_video_ids: set | None = None,
    variants_per_answer: int = 1,
    require_clip: bool = True,
    enable_judge: bool = True,
    cached_answers_only: bool = False,
):
    """
    Run V3 pipeline for a single category.

    Dual-pool architecture:
      Pool 1 (10 threads): Stage 1+2 — segment selection + answer extraction
      Pool 2 (N threads):  Stage 3-5 — question generation + hardening + distractors

    As each video finishes Stage 1+2, its work items are immediately submitted
    to Pool 2. This ensures QA generation starts as soon as possible.
    """
    if model_names is None:
        model_names = MODELS
    if api_keys is None:
        api_keys = []

    random.seed(seed)

    print(f"\n{'='*60}")
    print(f"  V3 Pipeline — {category}")
    print(f"  Models: {model_names}")
    print(f"  Workers: {workers} (Stage3-5) + 10 (Stage1-2)")
    print(f"  Output: {output_dir}")
    print(f"{'='*60}\n")

    pool = build_model_pool(model_names, api_keys, base_url)

    # Stage 6 judge client is optional. For bulk expansion, --no-judge avoids
    # unavailable vision-model channels and keeps generation throughput high.
    judge_clients = []
    if enable_judge:
        judge_clients = [
            QALLMClient(api_key=k, base_url=base_url, model="gemini-3-flash-preview",
                         temperature=0.1, max_retries=3, retry_delay=2.0, timeout=60, vision_timeout=90)
            for k in api_keys
        ]
    _judge_idx = [0]
    _judge_lock = Lock()
    def _get_judge():
        if not judge_clients:
            return None
        with _judge_lock:
            c = judge_clients[_judge_idx[0] % len(judge_clients)]
            _judge_idx[0] += 1
            return c

    transcripts = collect_transcripts(
        transcript_dir, category, max_videos,
        priority_video_ids=priority_video_ids,
        only_video_ids=only_video_ids,
    )
    print(f"  Found {len(transcripts)} transcripts for {category}")
    if not transcripts:
        return

    # ── Checkpoint state ──
    cat_dir = os.path.join(output_dir, category)
    os.makedirs(cat_dir, exist_ok=True)
    os.makedirs(os.path.join(cat_dir, "qa"), exist_ok=True)
    segments_file = os.path.join(cat_dir, f"{category}_segments.json")
    answers_file = os.path.join(cat_dir, f"{category}_answers.json")
    final_file = os.path.join(cat_dir, f"{category}_final.json")

    all_segments = load_json(segments_file) or {}
    all_answers = load_json(answers_file) or {}
    all_final = load_json(final_file) or []

    # Fast lookup of completed QA IDs
    done_ids = set()
    if skip_existing:
        qa_dir = os.path.join(cat_dir, "qa")
        if os.path.isdir(qa_dir):
            done_ids = {f.replace(".json", "") for f in os.listdir(qa_dir) if f.endswith(".json")}
    if cached_answers_only:
        before = len(transcripts)
        transcripts = [t for t in transcripts if t[2] in all_answers and all_answers.get(t[2])]
        print(f"  Cached-answers-only: {len(transcripts)}/{before} transcripts retained")
    print(f"  Already completed: {len(done_ids)} QA items")

    total_new = 0
    global_q_offset = len(done_ids)
    if target_total > 0:
        submit_limit = max(0, target_total - len(done_ids))
        print(f"  Target total: {target_total}; submit limit for this run: {submit_limit}")
    else:
        submit_limit = max_questions if max_questions > 0 else 0
        if submit_limit:
            print(f"  Max new questions for this run: {submit_limit}")
    submitted_new = 0

    # ── Pool 2: Stage 3-5 (large, long-running) ──
    qa_executor = ThreadPoolExecutor(max_workers=workers)
    qa_futures = []

    def _on_video_done(work_items):
        """Called when a video's Stage 1+2 completes. Submits Stage 3-6 tasks."""
        nonlocal submitted_new
        for vid_id, vid_path, a_idx, ans_data in work_items:
            for variant_index in range(max(1, variants_per_answer)):
                if submit_limit and submitted_new >= submit_limit:
                    return
                qa_id = make_id(category, vid_id, a_idx, variant_index)
                if qa_id in done_ids:
                    continue
                fut = qa_executor.submit(
                    _process_one_qa,
                    vid_id, vid_path, a_idx, ans_data,
                    category, pool, output_dir,
                    global_q_offset + submitted_new, skip_existing,
                    _get_judge(), variant_index, require_clip,
                )
                qa_futures.append(fut)
                submitted_new += 1

    # ── Pool 1: Stage 1+2 (small, feeds Pool 2) ──
    s12_workers = min(10, workers)
    s12_executor = ThreadPoolExecutor(max_workers=s12_workers)

    def _do_video(t_data_path_id):
        t_data, v_path, v_id = t_data_path_id
        return _process_video_stages_1_2(
            t_data, v_id, category, pool,
            all_segments, all_answers,
            segments_file, answers_file,
            skip_existing, 4,
        )

    print(f"\n  Submitting {len(transcripts)} videos to Stage 1+2 pool ({s12_workers} threads)...")
    s12_futures = {
        s12_executor.submit(_do_video, t): t[2]
        for t in transcripts
    }

    videos_done = 0
    for vfut in as_completed(s12_futures):
        vid_id = s12_futures[vfut]
        videos_done += 1
        try:
            work_items = vfut.result()
            if work_items:
                _on_video_done(work_items)
        except Exception as e:
            print(f"  [S1-2 ERR] {vid_id[:40]}: {e}")

        if submit_limit and submitted_new >= submit_limit:
            print(f"  [limit] Submitted requested QA count ({submitted_new}); no more QA tasks will be queued.")
            break

        if videos_done % 50 == 0:
            done_qa = sum(1 for f in qa_futures if f.done())
            print(f"  [progress] videos: {videos_done}/{len(transcripts)} | QA queued: {len(qa_futures)} | QA done: {done_qa}")

    s12_executor.shutdown(wait=False)
    print(f"\n  Stage 1+2 complete. {len(qa_futures)} QA items in flight (Pool 2: {workers} threads)...")

    # ── Collect Stage 3-5 results ──
    for fut in as_completed(qa_futures):
        try:
            result = fut.result()
        except Exception as e:
            print(f"    [ERR] {e}")
            continue

        if result is None or result.get("_existing"):
            continue

        with _write_lock:
            all_final.append(result)
            total_new += 1
            if total_new % 20 == 0:
                save_json(all_final, final_file)
                print(f"  [checkpoint] {total_new} new QA items generated")

    qa_executor.shutdown(wait=False)

    # Final checkpoint
    with _write_lock:
        save_json(all_final, final_file)

    print(f"\n{'='*60}")
    print(f"  V3 Pipeline Complete — {category}")
    print(f"  New: {total_new}")
    print(f"  Total: {len(all_final)}")
    print(f"  Output: {final_file}")
    print(f"{'='*60}\n")


# ==============================================================================
# CLI entry
# ==============================================================================


def load_video_id_set(path: str, category: str) -> set:
    """Load video IDs from newline text or JSON (list/dict)."""
    if not path:
        return set()
    p = Path(path).expanduser()
    if not p.is_file():
        print(f"  Video-list file not found: {p}")
        return set()
    if p.suffix.lower() == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data.get(category, data.get("videos", data.get("video_ids", [])))
        if isinstance(data, list):
            vals = data
        else:
            vals = []
    else:
        vals = [line.strip() for line in p.read_text(encoding="utf-8").splitlines()]
    out = set()
    for v in vals:
        if isinstance(v, str) and v.strip():
            out.add(v.strip())
        elif isinstance(v, dict):
            vv = v.get("video_id") or v.get("source_video") or v.get("id")
            if vv:
                out.add(str(vv).strip())
    return out


def load_keys_file(path: str) -> list[str]:
    if not path:
        return []
    p = Path(path).expanduser()
    if not p.is_file():
        print(f"  Keys file not found: {p}")
        return []
    return [line.strip() for line in p.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")]

def main():
    parser = argparse.ArgumentParser(description="V3 QA Pipeline")
    parser.add_argument("--category", required=True,
                        choices=list(CATEGORY_SHORT.keys()),
                        help="Art category")
    parser.add_argument("--transcript-dir", default="data/whisper_full/transcripts")
    parser.add_argument("--output-dir", default="data/gen_qa_v3")
    parser.add_argument("--api-key", default="",
                        help="Primary API key (reads from .env if empty)")
    parser.add_argument("--extra-keys", default="",
                        help="Comma-separated extra API keys for round-robin")
    parser.add_argument("--base-url", default="https://api.gpt.ge",
                        help="OpenAI-compatible root, e.g. https://YOUR_API_BASE_URL/v1")
    parser.add_argument("--keys-file", default="",
                        help="Newline-separated API keys; avoids exposing keys in process args")
    parser.add_argument("--models", default="gpt-5.4,gemini-3.1-pro-preview",
                        help="Comma-separated model names")
    parser.add_argument("--max-videos", type=int, default=0)
    parser.add_argument("--max-questions", type=int, default=0,
                        help="Stop after submitting/generating N new questions in this run")
    parser.add_argument("--target-total", type=int, default=0,
                        help="Desired completed QA JSON count in output/category/qa; submits only the missing amount")
    parser.add_argument("--priority-video-list", default="",
                        help="Text/JSON list of video IDs to process first, e.g. accepted/picked source videos")
    parser.add_argument("--only-video-list", default="",
                        help="Text/JSON list of video IDs to restrict generation to")
    parser.add_argument("--variants-per-answer", type=int, default=1,
                        help="Generate N question variants for each extracted answer/segment")
    parser.add_argument("--no-require-clip", dest="require_clip", action="store_false",
                        help="Allow QA JSON even if ffmpeg clip extraction failed")
    parser.add_argument("--no-judge", dest="enable_judge", action="store_false",
                        help="Skip Stage 6 vision-text alignment judge for high-throughput bulk generation")
    parser.add_argument("--cached-answers-only", action="store_true",
                        help="Skip Stage1/2 for uncached videos and generate only from existing answer cache")
    parser.set_defaults(require_clip=True, enable_judge=True)
    parser.add_argument("--skip-existing", action="store_true", default=True)
    parser.add_argument("--no-skip", dest="skip_existing", action="store_false")
    parser.add_argument("--workers", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Load API keys. Prefer --keys-file to avoid exposing keys in argv/logs.
    api_keys = []
    api_keys.extend(load_keys_file(args.keys_file))

    api_key = args.api_key
    if not api_key:
        env_path = os.path.join(os.path.dirname(__file__), "../../.env")
        if os.path.isfile(env_path):
            for line in open(env_path):
                if line.startswith("my-cc-key="):
                    api_key = line.strip().split("=", 1)[1]
                    break
    if api_key:
        api_keys.insert(0, api_key)
    if args.extra_keys:
        api_keys.extend([k.strip() for k in args.extra_keys.split(",") if k.strip()])
    api_keys = list(dict.fromkeys([k for k in api_keys if k]))
    if not api_keys:
        print("ERROR: No API key. Use --keys-file, --api-key, --extra-keys, or set my-cc-key in .env")
        sys.exit(1)
    print(f"  API keys: {len(api_keys)}")

    model_names = [m.strip() for m in args.models.split(",") if m.strip()]
    priority_video_ids = load_video_id_set(args.priority_video_list, args.category)
    only_video_ids = load_video_id_set(args.only_video_list, args.category)
    if priority_video_ids:
        print(f"  Priority videos: {len(priority_video_ids)}")
    if only_video_ids:
        print(f"  Restricted videos: {len(only_video_ids)}")

    run_pipeline(
        category=args.category,
        transcript_dir=args.transcript_dir,
        output_dir=args.output_dir,
        api_keys=api_keys,
        base_url=args.base_url,
        model_names=model_names,
        max_videos=args.max_videos,
        max_questions=args.max_questions,
        target_total=args.target_total,
        skip_existing=args.skip_existing,
        workers=args.workers,
        seed=args.seed,
        priority_video_ids=priority_video_ids,
        only_video_ids=only_video_ids,
        variants_per_answer=args.variants_per_answer,
        require_clip=args.require_clip,
        enable_judge=args.enable_judge,
        cached_answers_only=args.cached_answers_only,
    )


if __name__ == "__main__":
    main()
