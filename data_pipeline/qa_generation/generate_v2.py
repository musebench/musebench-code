#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
V2 QA Generation Pipeline — transcript-based QA

Reads v1 QA output from data/gen_qa_clips/{category}/**/*_qa.json,
creates one v2 question per clip that has a video_clip + supporting_transcript.

Three-stage pipeline (sequential across stages, parallel within each stage):
  1. Generate  — create 1 QA item per transcript excerpt (random model)
  2. Polish    — verify/fix with a different model
  3. Distract  — generate distractors + assemble final options

Usage:
  python -m src.qa.generate_v2 --category cinematic_arts
  python -m src.qa.generate_v2 --category cinematic_arts --workers 10 --skip-existing
"""
from __future__ import annotations

import argparse
import json
import os
import random
import string
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import cycle
from pathlib import Path
from threading import Lock

from src.qa.llm_client import QALLMClient
from src.qa.config import QA_CATEGORY_CONFIGS, build_distractor_prompt
from src.qa.config_v2 import build_v2_generation_prompt, build_v2_polish_prompt


# ==============================================================================
# JSON I/O helpers (mirrors generate.py)
# ==============================================================================

def save_json(data: dict | list, path: str):
    """Save JSON file with directory creation."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_json(path: str) -> dict | list | None:
    """Load JSON file, return None if missing."""
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ==============================================================================
# Step 1: Collect clips from v1 output
# ==============================================================================

def collect_v1_clips(input_dir: str, category: str, max_videos: int = 0) -> list[dict]:
    """
    Scan v1 QA output files and collect clips with video_clip + supporting_transcript.

    Returns a flat list of dicts, each representing one clip/question from v1:
      {
        "video_id": str,
        "category": str,
        "video_clip": str,
        "supporting_transcript": str,
        "source_question": str,   # original v1 question text (for reference)
        "v1_file": str,           # path to source v1 file
      }
    """
    cat_dir = os.path.join(input_dir, category)
    if not os.path.isdir(cat_dir):
        print(f"  [collect] Category directory not found: {cat_dir}")
        return []

    # Find all *_qa.json files (prefer _qa.json over _qa_final.json)
    qa_files: list[str] = []
    for root, _dirs, files in os.walk(cat_dir):
        for fname in files:
            if fname.endswith("_qa.json"):
                qa_files.append(os.path.join(root, fname))

    qa_files.sort()

    if max_videos > 0:
        # Deduplicate by video directory, then limit
        seen_dirs: set[str] = set()
        limited: list[str] = []
        for f in qa_files:
            d = os.path.dirname(f)
            if d not in seen_dirs:
                seen_dirs.add(d)
                limited.append(f)
                if len(seen_dirs) >= max_videos:
                    break
        # Now include all qa files from those directories
        qa_files = [f for f in qa_files if os.path.dirname(f) in seen_dirs]

    clips: list[dict] = []
    for qa_path in qa_files:
        data = load_json(qa_path)
        if not data or not isinstance(data, dict):
            continue
        video_id = data.get("video_id", "")
        cat = data.get("category", category)
        questions = data.get("questions", [])
        for q in questions:
            vc = q.get("video_clip", "")
            st = q.get("supporting_transcript", "")
            if vc and st and len(st.strip()) > 20:
                clips.append({
                    "video_id": video_id,
                    "category": cat,
                    "video_clip": vc,
                    "supporting_transcript": st,
                    "source_question": q.get("question", ""),
                    "v1_file": qa_path,
                })

    print(f"  [collect] Found {len(clips)} clips with transcripts "
          f"from {len(qa_files)} v1 QA files")
    return clips


# ==============================================================================
# Step 2: Assign question type + option count
# ==============================================================================

def assign_question_config(clips: list[dict], seed: int = 42) -> list[dict]:
    """
    Assign question_type and num_options to each clip.

    - 50/50 split: first half = single_select, second half = multi_select
    - Uniform 4/5/6/7 options: clip_index % 4 -> [4, 5, 6, 7]
    - For multi_select: num_correct is 2 or 3 (alternating)
    """
    rng = random.Random(seed)
    indices = list(range(len(clips)))
    rng.shuffle(indices)

    half = len(indices) // 2
    single_set = set(indices[:half])

    option_cycle = [4, 5, 6, 7]

    for i, clip in enumerate(clips):
        num_options = option_cycle[i % 4]
        if i in single_set:
            clip["question_type"] = "single_select"
            clip["num_options"] = num_options
            clip["num_correct"] = 1
        else:
            clip["question_type"] = "multi_select"
            clip["num_options"] = num_options
            # Alternate between 2 and 3 correct answers
            clip["num_correct"] = 2 if (i % 2 == 0) else 3
            # Ensure num_correct < num_options
            if clip["num_correct"] >= clip["num_options"]:
                clip["num_correct"] = clip["num_options"] - 1

    print(f"  [assign] Single-select: {sum(1 for c in clips if c['question_type'] == 'single_select')}, "
          f"Multi-select: {sum(1 for c in clips if c['question_type'] == 'multi_select')}")
    return clips


# ==============================================================================
# Model pool helpers
# ==============================================================================

class ModelPool:
    """Thread-safe round-robin pool of (model_name, QALLMClient) pairs."""

    def __init__(self, clients: dict[str, QALLMClient]):
        """clients: {model_name: QALLMClient}"""
        self._items = list(clients.items())  # [(name, client), ...]
        self._cycle = cycle(range(len(self._items)))
        self._lock = Lock()

    def get(self) -> tuple[str, QALLMClient]:
        """Return (model_name, client) in round-robin order."""
        with self._lock:
            idx = next(self._cycle)
        return self._items[idx]

    def get_different(self, exclude_model: str) -> tuple[str, QALLMClient]:
        """Return a client whose model name differs from exclude_model."""
        with self._lock:
            for _ in range(len(self._items)):
                idx = next(self._cycle)
                name, client = self._items[idx]
                if name != exclude_model:
                    return name, client
        # Fallback: return any
        return self._items[0]

    def random_pick(self, rng: random.Random) -> tuple[str, QALLMClient]:
        """Randomly pick a model."""
        name, client = rng.choice(self._items)
        return name, client

    def __len__(self):
        return len(self._items)


def build_model_pool(
    model_names: list[str],
    api_key: str,
    base_url: str = "https://api.gpt.ge",
) -> ModelPool:
    """Create a ModelPool from a list of model name strings."""
    clients: dict[str, QALLMClient] = {}
    for name in model_names:
        clients[name] = QALLMClient(
            api_key=api_key,
            base_url=base_url,
            model=name,
            temperature=0.4,
            max_retries=8,
            retry_delay=2.0,
            timeout=90,
        )
    return ModelPool(clients)


# ==============================================================================
# Stage 1: Generate questions (parallel)
# ==============================================================================

def generate_one_qa(
    clip: dict,
    client: QALLMClient,
    model_name: str,
    category: str,
) -> dict:
    """
    Generate one QA item from a clip's transcript.

    Returns the clip dict augmented with:
      - "generated_qa": the parsed QA dict from the LLM
      - "generation_model": model name used
    Or raises on failure.
    """
    sys_prompt, usr_prompt = build_v2_generation_prompt(
        category=category,
        transcript=clip["supporting_transcript"],
        question_type=clip["question_type"],
        num_correct=clip.get("num_correct", 1),
    )

    result = client.call_text_json(sys_prompt, usr_prompt)

    # Validate minimal fields
    if "_parse_error" in result:
        raise ValueError(f"LLM returned unparseable JSON: {result.get('raw_text', '')[:200]}")

    if "question" not in result:
        raise ValueError(f"Missing 'question' field in LLM response: {list(result.keys())}")

    # Normalize question_type
    result.setdefault("question_type", clip["question_type"])
    result.setdefault("difficulty", "intermediate")

    clip["generated_qa"] = result
    clip["generation_model"] = model_name
    return clip


def stage_generate(
    clips: list[dict],
    pool: ModelPool,
    workers: int,
    category: str,
    cache_dir: str,
    skip_existing: bool,
    seed: int = 42,
) -> list[dict]:
    """
    Stage 1: Generate one question per clip in parallel.

    Writes per-clip cache files for resume. Returns list of successfully processed clips.
    """
    print(f"\n{'='*60}")
    print(f"Stage 1: GENERATE ({len(clips)} clips, {workers} workers)")
    print(f"{'='*60}")

    os.makedirs(cache_dir, exist_ok=True)
    rng = random.Random(seed)

    results: list[dict] = []
    to_process: list[tuple[int, dict]] = []

    # Check cache
    for i, clip in enumerate(clips):
        cache_path = os.path.join(cache_dir, f"gen_{i:05d}.json")
        if skip_existing and os.path.exists(cache_path):
            cached = load_json(cache_path)
            if cached and "generated_qa" in cached:
                results.append(cached)
                continue
        to_process.append((i, clip))

    if not to_process:
        print(f"  All {len(clips)} clips already cached. Skipping generation.")
        return results

    print(f"  Cached: {len(results)}, To generate: {len(to_process)}")

    # Pre-assign models (random per clip)
    assignments: list[tuple[int, dict, str, QALLMClient]] = []
    for idx, clip in to_process:
        model_name, client = pool.random_pick(rng)
        assignments.append((idx, clip, model_name, client))

    completed = 0
    failed = 0

    def _worker(idx: int, clip: dict, model_name: str, client: QALLMClient):
        nonlocal completed, failed
        cache_path = os.path.join(cache_dir, f"gen_{idx:05d}.json")
        try:
            result = generate_one_qa(clip, client, model_name, category)
            save_json(result, cache_path)
            return result
        except Exception as e:
            # Retry once with a different model
            try:
                alt_name, alt_client = pool.get_different(model_name)
                result = generate_one_qa(clip, alt_client, alt_name, category)
                save_json(result, cache_path)
                return result
            except Exception as e2:
                print(f"  [gen] SKIP clip {idx}: {e2}")
                return None

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(_worker, idx, clip, mn, cl): idx
            for idx, clip, mn, cl in assignments
        }

        for future in as_completed(futures):
            idx = futures[future]
            try:
                result = future.result()
                if result is not None:
                    results.append(result)
                    completed += 1
                else:
                    failed += 1
            except Exception as e:
                failed += 1
                print(f"  [gen] Exception for clip {idx}: {e}")

            total_done = completed + failed
            if total_done % 50 == 0 or total_done == len(to_process):
                print(f"  [gen] Progress: {total_done}/{len(to_process)} "
                      f"(ok={completed}, fail={failed})")

    print(f"  Stage 1 done: {completed} generated, {failed} failed, "
          f"{len(results)} total")
    return results


# ==============================================================================
# Stage 2: Polish / Verify (parallel, different model)
# ==============================================================================

def polish_one_qa(
    item: dict,
    client: QALLMClient,
    model_name: str,
    category: str,
) -> dict:
    """
    Polish/verify one QA item. Returns item augmented with:
      - "polished_qa": verified QA dict
      - "polish_model": model name used
    """
    qa = item["generated_qa"]
    qa_json_str = json.dumps(qa, ensure_ascii=False, indent=2)

    sys_prompt, usr_prompt = build_v2_polish_prompt(
        category=category,
        transcript=item["supporting_transcript"],
        question_json=qa_json_str,
    )

    result = client.call_text_json(sys_prompt, usr_prompt)

    if "_parse_error" in result:
        raise ValueError(f"Polish LLM returned unparseable JSON")

    if "question" not in result:
        raise ValueError(f"Missing 'question' in polish response")

    # Preserve question_type from generation stage
    result.setdefault("question_type", qa.get("question_type", "single_select"))
    result.setdefault("difficulty", qa.get("difficulty", "intermediate"))
    result.setdefault("sub_domain", qa.get("sub_domain", ""))

    item["polished_qa"] = result
    item["polish_model"] = model_name
    return item


def stage_polish(
    items: list[dict],
    pool: ModelPool,
    workers: int,
    category: str,
    cache_dir: str,
    skip_existing: bool,
) -> list[dict]:
    """
    Stage 2: Polish all generated QA items in parallel (different model from generation).
    """
    print(f"\n{'='*60}")
    print(f"Stage 2: POLISH ({len(items)} items, {workers} workers)")
    print(f"{'='*60}")

    os.makedirs(cache_dir, exist_ok=True)

    results: list[dict] = []
    to_process: list[tuple[int, dict]] = []

    for i, item in enumerate(items):
        cache_path = os.path.join(cache_dir, f"pol_{i:05d}.json")
        if skip_existing and os.path.exists(cache_path):
            cached = load_json(cache_path)
            if cached and "polished_qa" in cached:
                results.append(cached)
                continue
        to_process.append((i, item))

    if not to_process:
        print(f"  All {len(items)} items already cached. Skipping polish.")
        return results

    print(f"  Cached: {len(results)}, To polish: {len(to_process)}")

    completed = 0
    failed = 0

    def _worker(idx: int, item: dict):
        nonlocal completed, failed
        cache_path = os.path.join(cache_dir, f"pol_{idx:05d}.json")
        gen_model = item.get("generation_model", "")
        model_name, client = pool.get_different(gen_model)
        try:
            result = polish_one_qa(item, client, model_name, category)
            save_json(result, cache_path)
            return result
        except Exception as e:
            # Retry once
            try:
                alt_name, alt_client = pool.get_different(model_name)
                result = polish_one_qa(item, alt_client, alt_name, category)
                save_json(result, cache_path)
                return result
            except Exception as e2:
                print(f"  [polish] SKIP item {idx}: {e2}")
                return None

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(_worker, idx, item): idx
            for idx, item in to_process
        }

        for future in as_completed(futures):
            idx = futures[future]
            try:
                result = future.result()
                if result is not None:
                    results.append(result)
                    completed += 1
                else:
                    failed += 1
            except Exception as e:
                failed += 1
                print(f"  [polish] Exception for item {idx}: {e}")

            total_done = completed + failed
            if total_done % 50 == 0 or total_done == len(to_process):
                print(f"  [polish] Progress: {total_done}/{len(to_process)} "
                      f"(ok={completed}, fail={failed})")

    print(f"  Stage 2 done: {completed} polished, {failed} failed, "
          f"{len(results)} total")
    return results


# ==============================================================================
# Stage 3: Generate distractors + assemble options
# ==============================================================================

def _assemble_options(
    question_type: str,
    correct_answers: list[str],
    distractors: list[dict],
    num_options: int,
    rng: random.Random,
) -> tuple[dict[str, str], str | list[str], str | list[str], dict[str, str]]:
    """
    Assemble shuffled options from correct answers + distractors.

    Returns:
        (options_dict, correct_answer_label, correct_answer_text, misconception_types)
    """
    labels = list(string.ascii_uppercase[:num_options])  # A, B, C, ...

    # Build list of (text, is_correct, misconception_type)
    entries: list[tuple[str, bool, str]] = []

    for ans in correct_answers:
        entries.append((ans, True, ""))

    for d in distractors:
        text = d.get("text", d.get("distractor", ""))
        mtype = d.get("misconception_type", "unknown")
        entries.append((text, False, mtype))

    # Trim or pad to num_options
    if len(entries) > num_options:
        # Keep all correct, trim distractors
        correct_entries = [e for e in entries if e[1]]
        distractor_entries = [e for e in entries if not e[1]]
        entries = correct_entries + distractor_entries[:num_options - len(correct_entries)]
    elif len(entries) < num_options:
        # Pad with placeholder distractors (should not happen normally)
        while len(entries) < num_options:
            entries.append(("None of the above.", False, "filler"))

    rng.shuffle(entries)

    options: dict[str, str] = {}
    misconception_types: dict[str, str] = {}
    correct_labels: list[str] = []
    correct_texts: list[str] = []

    for label, (text, is_correct, mtype) in zip(labels, entries):
        options[label] = text
        if not is_correct and mtype:
            misconception_types[label] = mtype
        if is_correct:
            correct_labels.append(label)
            correct_texts.append(text)

    if question_type == "single_select":
        return (
            options,
            correct_labels[0] if correct_labels else "A",
            correct_texts[0] if correct_texts else "",
            misconception_types,
        )
    else:
        return (
            options,
            sorted(correct_labels),
            correct_texts,
            misconception_types,
        )


def generate_distractors_one(
    item: dict,
    client: QALLMClient,
    category: str,
    rng: random.Random,
) -> dict:
    """
    Generate distractors for one QA item and assemble final options.

    Returns item augmented with final assembled fields.
    """
    qa = item.get("polished_qa", item.get("generated_qa", {}))
    question_type = qa.get("question_type", item.get("question_type", "single_select"))
    num_options = item.get("num_options", 4)
    num_correct = item.get("num_correct", 1)

    # Extract correct answer(s)
    if question_type == "multi_select":
        correct_answers = qa.get("correct_answers", [])
        if not correct_answers and "correct_answer" in qa:
            correct_answers = [qa["correct_answer"]]
        num_correct_actual = len(correct_answers)
    else:
        ca = qa.get("correct_answer", "")
        correct_answers = [ca] if ca else []
        num_correct_actual = 1

    num_distractors = num_options - num_correct_actual
    if num_distractors < 1:
        num_distractors = num_options - 1
        correct_answers = correct_answers[:1]
        num_correct_actual = 1

    # Build distractor prompt (reusing v1 config)
    correct_text = " | ".join(correct_answers) if len(correct_answers) > 1 else (correct_answers[0] if correct_answers else "")
    sub_domain = qa.get("sub_domain", "")

    sys_prompt, usr_prompt = build_distractor_prompt(
        category=category,
        sub_domain=sub_domain,
        question=qa.get("question", ""),
        correct_answer=correct_text,
        num_distractors=num_distractors,
        question_type=question_type,
    )

    result = client.call_text_json(sys_prompt, usr_prompt)
    distractors = result.get("distractors", [])

    if not distractors or "_parse_error" in result:
        raise ValueError("Failed to parse distractor response")

    # Assemble options
    options, correct_label, correct_text_out, misconception_types = _assemble_options(
        question_type=question_type,
        correct_answers=correct_answers,
        distractors=distractors,
        num_options=num_options,
        rng=rng,
    )

    item["final"] = {
        "question": qa.get("question", ""),
        "question_type": question_type,
        "num_options": num_options,
        "options": options,
        "correct_answer": correct_label,
        "correct_answer_text": correct_text_out,
        "difficulty": qa.get("difficulty", "intermediate"),
        "sub_domain": sub_domain,
        "video_clip": item.get("video_clip", ""),
        "supporting_transcript": item.get("supporting_transcript", ""),
        "generation_model": item.get("generation_model", ""),
        "polish_model": item.get("polish_model", ""),
        "misconception_types": misconception_types,
    }
    return item


def stage_distractors(
    items: list[dict],
    pool: ModelPool,
    workers: int,
    category: str,
    cache_dir: str,
    skip_existing: bool,
    seed: int = 42,
) -> list[dict]:
    """
    Stage 3: Generate distractors + assemble options for all items in parallel.
    """
    print(f"\n{'='*60}")
    print(f"Stage 3: DISTRACTORS ({len(items)} items, {workers} workers)")
    print(f"{'='*60}")

    os.makedirs(cache_dir, exist_ok=True)
    rng = random.Random(seed)

    results: list[dict] = []
    to_process: list[tuple[int, dict]] = []

    for i, item in enumerate(items):
        cache_path = os.path.join(cache_dir, f"dist_{i:05d}.json")
        if skip_existing and os.path.exists(cache_path):
            cached = load_json(cache_path)
            if cached and "final" in cached:
                results.append(cached)
                continue
        to_process.append((i, item))

    if not to_process:
        print(f"  All {len(items)} items already cached. Skipping distractors.")
        return results

    print(f"  Cached: {len(results)}, To process: {len(to_process)}")

    # Pre-generate per-item RNG seeds for reproducibility in threads
    item_seeds = {idx: rng.randint(0, 2**31) for idx, _ in to_process}

    completed = 0
    failed = 0

    def _worker(idx: int, item: dict):
        nonlocal completed, failed
        cache_path = os.path.join(cache_dir, f"dist_{idx:05d}.json")
        local_rng = random.Random(item_seeds[idx])
        model_name, client = pool.get()
        try:
            result = generate_distractors_one(item, client, category, local_rng)
            save_json(result, cache_path)
            return result
        except Exception as e:
            # Retry once
            try:
                alt_name, alt_client = pool.get_different(model_name)
                result = generate_distractors_one(item, alt_client, category, local_rng)
                save_json(result, cache_path)
                return result
            except Exception as e2:
                print(f"  [dist] SKIP item {idx}: {e2}")
                return None

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(_worker, idx, item): idx
            for idx, item in to_process
        }

        for future in as_completed(futures):
            idx = futures[future]
            try:
                result = future.result()
                if result is not None:
                    results.append(result)
                    completed += 1
                else:
                    failed += 1
            except Exception as e:
                failed += 1
                print(f"  [dist] Exception for item {idx}: {e}")

            total_done = completed + failed
            if total_done % 50 == 0 or total_done == len(to_process):
                print(f"  [dist] Progress: {total_done}/{len(to_process)} "
                      f"(ok={completed}, fail={failed})")

    print(f"  Stage 3 done: {completed} assembled, {failed} failed, "
          f"{len(results)} total")
    return results


# ==============================================================================
# Write output
# ==============================================================================

def write_v2_output(
    results: list[dict],
    output_dir: str,
    category: str,
) -> int:
    """
    Group results by video_id and write per-video v2 QA files.

    Output path: {output_dir}/{category}/{video_id}/{video_id}_v2_qa.json

    Returns the number of files written.
    """
    # Group by video_id
    by_video: dict[str, list[dict]] = {}
    for item in results:
        if "final" not in item:
            continue
        vid = item.get("video_id", "unknown")
        by_video.setdefault(vid, []).append(item["final"])

    written = 0
    for video_id, questions in by_video.items():
        # Sanitize video_id for use as directory name
        safe_vid = video_id.replace("/", "_").replace("\\", "_")
        vid_dir = os.path.join(output_dir, category, safe_vid)
        out_path = os.path.join(vid_dir, f"{safe_vid}_v2_qa.json")

        output_data = {
            "video_id": video_id,
            "category": category,
            "pipeline_version": "v2",
            "questions": questions,
        }

        save_json(output_data, out_path)
        written += 1

    print(f"\n  [output] Wrote {written} v2 QA files "
          f"({sum(len(qs) for qs in by_video.values())} total questions)")
    return written


# ==============================================================================
# CLI + Main
# ==============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="V2 QA Generation Pipeline (transcript-based)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--category", required=True,
        help="Art category (e.g., cinematic_arts, static_visual_arts)",
    )
    parser.add_argument(
        "--input-dir", default="data/gen_qa_clips",
        help="Input directory with v1 QA files (default: data/gen_qa_clips)",
    )
    parser.add_argument(
        "--output-dir", default="data/gen_qa_clips_v2",
        help="Output directory for v2 QA files (default: data/gen_qa_clips_v2)",
    )
    parser.add_argument(
        "--models",
        default="gpt-5.4,claude-sonnet-4-6,gemini-3.1-pro-preview",
        help="Comma-separated model names for generation",
    )
    parser.add_argument(
        "--workers", type=int, default=20,
        help="Number of parallel workers per stage (default: 20)",
    )
    parser.add_argument(
        "--skip-existing", action="store_true",
        help="Skip clips that already have cached stage results",
    )
    parser.add_argument(
        "--max-videos", type=int, default=0,
        help="Max videos to process (0 = all, default: 0)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--env-path", default=".env",
        help="Path to .env file with API key (default: .env)",
    )
    parser.add_argument(
        "--key-name", default="my-cc-key",
        help="Key name in .env file (default: my-cc-key)",
    )
    parser.add_argument(
        "--extra-keys", default="",
        help="Comma-separated extra key names for additional API keys",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    category = args.category
    seed = args.seed

    # Validate category
    if category not in QA_CATEGORY_CONFIGS:
        print(f"ERROR: Unknown category '{category}'. "
              f"Available: {list(QA_CATEGORY_CONFIGS.keys())}")
        sys.exit(1)

    print(f"V2 QA Pipeline — category: {category}")
    print(f"  Input:  {args.input_dir}")
    print(f"  Output: {args.output_dir}")
    print(f"  Models: {args.models}")
    print(f"  Workers: {args.workers}")
    print(f"  Seed: {seed}")
    start_time = time.time()

    # ---- Load API keys ----
    api_keys: list[str] = []
    try:
        primary_key = QALLMClient.load_api_key(args.env_path, args.key_name)
        api_keys.append(primary_key)
    except (FileNotFoundError, ValueError) as e:
        print(f"ERROR: Could not load API key: {e}")
        sys.exit(1)

    if args.extra_keys:
        for kn in args.extra_keys.split(","):
            kn = kn.strip()
            if not kn:
                continue
            try:
                k = QALLMClient.load_api_key(args.env_path, kn)
                api_keys.append(k)
            except (FileNotFoundError, ValueError) as e:
                print(f"  WARNING: Could not load extra key '{kn}': {e}")

    # ---- Build model pool ----
    model_names = [m.strip() for m in args.models.split(",") if m.strip()]
    if not model_names:
        print("ERROR: No model names provided")
        sys.exit(1)

    # Use primary API key for all models (all go through same gateway)
    pool = build_model_pool(model_names, api_keys[0])
    print(f"  Model pool: {len(pool)} models")

    # ---- Step 1: Collect v1 clips ----
    clips = collect_v1_clips(args.input_dir, category, args.max_videos)
    if not clips:
        print("No clips found. Exiting.")
        sys.exit(0)

    # ---- Step 2: Assign question config ----
    clips = assign_question_config(clips, seed=seed)

    # ---- Cache directory ----
    cache_base = os.path.join(args.output_dir, ".cache", category)

    # ---- Stage 1: Generate ----
    generated = stage_generate(
        clips, pool, args.workers, category,
        cache_dir=os.path.join(cache_base, "stage1_gen"),
        skip_existing=args.skip_existing,
        seed=seed,
    )

    if not generated:
        print("No questions generated. Exiting.")
        sys.exit(0)

    # ---- Stage 2: Polish ----
    polished = stage_polish(
        generated, pool, args.workers, category,
        cache_dir=os.path.join(cache_base, "stage2_pol"),
        skip_existing=args.skip_existing,
    )

    if not polished:
        print("No questions survived polish stage. Exiting.")
        sys.exit(0)

    # ---- Stage 3: Distractors ----
    assembled = stage_distractors(
        polished, pool, args.workers, category,
        cache_dir=os.path.join(cache_base, "stage3_dist"),
        skip_existing=args.skip_existing,
        seed=seed,
    )

    if not assembled:
        print("No questions survived distractor stage. Exiting.")
        sys.exit(0)

    # ---- Write output ----
    n_written = write_v2_output(assembled, args.output_dir, category)

    elapsed = time.time() - start_time
    print(f"\nV2 Pipeline complete in {elapsed:.1f}s")
    print(f"  Category: {category}")
    print(f"  Files written: {n_written}")
    print(f"  Total questions: {sum(1 for r in assembled if 'final' in r)}")


if __name__ == "__main__":
    main()
