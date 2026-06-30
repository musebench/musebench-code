"""
QA Benchmark Generation module

Five-stage pipeline:
  A. Video segmentation and frame extraction (segment)
  B. Generate clip-level visual descriptions (describe)
  C. QA generation — correct answer first (generate)
  D. Generate distractors (distract)
  E. Video clip extraction (extract)

Usage:
  python -m src.qa --category cinematic_arts --phase all
  python -m src.qa --test-api
"""
from .llm_client import QALLMClient, create_client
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
    get_video_duration,
)

__all__ = [
    "QALLMClient",
    "create_client",
    "QA_CATEGORY_CONFIGS",
    "build_clip_description_prompt",
    "build_qa_generation_prompt",
    "build_clip_matching_prompt",
    "build_distractor_prompt",
    "get_all_categories",
    "get_sub_domains",
    "segment_video",
    "extract_clip_frames",
    "merge_clips",
    "split_transcript_to_clips",
    "get_video_duration",
]
