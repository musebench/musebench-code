#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Video clip processor
Handles video segmentation, frame extraction (base64 encoded), and clip merging

Core functions:
1. segment_video(): Split video into a list of clips of fixed duration
2. extract_clip_frames(): Extract 1fps key frames from a clip (returns base64)
3. merge_clips(): Concatenate specified clips into a single video file
4. get_video_duration(): Get video duration
"""
from __future__ import annotations

import base64
import bisect
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Optional


# ==============================================================================
# Video info
# ==============================================================================

def get_video_duration(video_path: str) -> float:
    """
    用 ffprobe Get video duration（秒）

    Args:
        video_path: Video file path

    Returns:
        Duration (seconds), returns -1 on failure
    """
    try:
        result = subprocess.run(
            [
                "ffprobe", "-v", "quiet",
                "-print_format", "json",
                "-show_format",
                video_path,
            ],
            capture_output=True, text=True, timeout=30,
        )
        info = json.loads(result.stdout)
        return float(info["format"]["duration"])
    except Exception as e:
        print(f"  ⚠️  Get video duration失败 {video_path}: {e}")
        return -1.0


def get_video_fps(video_path: str) -> float:
    """Get video frame rate"""
    try:
        result = subprocess.run(
            [
                "ffprobe", "-v", "quiet",
                "-select_streams", "v:0",
                "-print_format", "json",
                "-show_streams",
                video_path,
            ],
            capture_output=True, text=True, timeout=30,
        )
        info = json.loads(result.stdout)
        fps_str = info["streams"][0].get("r_frame_rate", "30/1")
        num, den = fps_str.split("/")
        return float(num) / float(den)
    except Exception:
        return 30.0


# ==============================================================================
# Video segmentation
# ==============================================================================

def segment_video(
    video_path: str,
    clip_duration: float = 5.0,
) -> list[dict]:
    """
    Split video into a list of clips of fixed duration

    Args:
        video_path: Video file path
        clip_duration: Duration of each clip (seconds), default 5 seconds

    Returns:
        clip List, each element:
        {
            "clip_num": int,
            "start_time": float,
            "end_time": float,
            "duration": float,
        }
    """
    total_duration = get_video_duration(video_path)
    if total_duration <= 0:
        return []

    clips = []
    start = 0.0
    clip_num = 0
    while start < total_duration:
        end = min(start + clip_duration, total_duration)
        if end - start < 0.5:  # Skip trailing segment shorter than 0.5 seconds
            break
        clips.append({
            "clip_num": clip_num,
            "start_time": round(start, 3),
            "end_time": round(end, 3),
            "duration": round(end - start, 3),
        })
        start = end
        clip_num += 1

    return clips


# ==============================================================================
# Frame extraction
# ==============================================================================

def sample_uniform_items(items: list, max_items: int | None) -> list:
    """Uniformly sample an ordered list down to at most ``max_items`` elements."""
    if max_items is None or max_items <= 0 or len(items) <= max_items:
        return items

    if max_items == 1:
        return [items[0]]

    last_index = len(items) - 1
    sampled_indices = [
        round(i * last_index / (max_items - 1))
        for i in range(max_items)
    ]
    return [items[idx] for idx in sampled_indices]

def extract_clip_frames_decord(
    video_path: str,
    start_time: float,
    end_time: float,
    fps: float = 1,
    max_size_bytes: int = 4 * 1024 * 1024,
    max_frames: int | None = None,
) -> list[str]:
    """
    Use decord to extract frames from a video clip at the specified fps, returning a list of base64-encoded frames

    Args:
        video_path: Video file path
        start_time: Start time (seconds)
        end_time: End time (seconds)
        fps: Sampling frame rate (default 1fps)
        max_size_bytes: Maximum size per frame (bytes)

    Returns:
        base64 List of encoded frames
    """
    try:
        from decord import VideoReader, cpu
        import numpy as np
    except ImportError:
        if not getattr(extract_clip_frames_decord, '_warned', False):
            print("  ⚠️  decord Unavailable, fall back to ffmpeg frame extraction")
            extract_clip_frames_decord._warned = True
        return extract_clip_frames_ffmpeg(
            video_path, start_time, end_time, fps, max_frames=max_frames
        )

    try:
        import cv2
    except ImportError:
        return extract_clip_frames_ffmpeg(
            video_path, start_time, end_time, fps, max_frames=max_frames
        )

    try:
        vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
        original_fps = vr.get_avg_fps()
        total_frames = len(vr)

        start_frame = int(start_time * original_fps)
        end_frame = min(int(end_time * original_fps), total_frames - 1)
        sample_interval = max(int(original_fps / fps), 1)

        frame_indices = list(range(start_frame, end_frame + 1, sample_interval))
        frame_indices = sample_uniform_items(frame_indices, max_frames)
        if not frame_indices:
            return []

        frames = vr.get_batch(frame_indices).asnumpy()
        base64_frames = []

        for frame_rgb in frames:
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            _, buffer = cv2.imencode(".png", frame_bgr)
            encoded = base64.b64encode(buffer).decode("utf-8")

            # Compress frames that are too large
            while len(encoded.encode("utf-8")) > max_size_bytes:
                h, w = frame_bgr.shape[:2]
                frame_bgr = cv2.resize(
                    frame_bgr,
                    (int(w * 0.9), int(h * 0.9)),
                    interpolation=cv2.INTER_AREA,
                )
                _, buffer = cv2.imencode(".png", frame_bgr)
                encoded = base64.b64encode(buffer).decode("utf-8")

            base64_frames.append(encoded)

        return base64_frames

    except Exception as e:
        print(f"  ⚠️  decord Frame extraction failed: {e}，Falling back to ffmpeg")
        return extract_clip_frames_ffmpeg(
            video_path, start_time, end_time, fps, max_frames=max_frames
        )


def extract_clip_frames_ffmpeg(
    video_path: str,
    start_time: float,
    end_time: float,
    fps: float = 1,
    max_frames: int | None = None,
) -> list[str]:
    """
    Use ffmpeg to extract frames from the video clip, returning a list of base64-encoded frames (fallback)
    """
    base64_frames = []
    with tempfile.TemporaryDirectory() as tmpdir:
        duration = end_time - start_time
        try:
            subprocess.run(
                [
                    "ffmpeg", "-v", "quiet",
                    "-ss", str(start_time),
                    "-i", video_path,
                    "-t", str(duration),
                    "-vf", f"fps={fps}",
                    "-q:v", "2",
                    os.path.join(tmpdir, "frame_%04d.png"),
                ],
                capture_output=True, check=True, timeout=60,
            )
        except Exception as e:
            print(f"  ⚠️  ffmpeg Frame extraction failed: {e}")
            return []

        frame_files = sorted(
            f for f in os.listdir(tmpdir) if f.startswith("frame_") and f.endswith(".png")
        )
        frame_files = sample_uniform_items(frame_files, max_frames)

        for fname in frame_files:
            fpath = os.path.join(tmpdir, fname)
            with open(fpath, "rb") as f:
                encoded = base64.b64encode(f.read()).decode("utf-8")
                base64_frames.append(encoded)

    return base64_frames


def extract_clip_frames(
    video_path: str,
    clip: dict,
    fps: float = 1,
    backend: str = "auto",
    max_frames: int | None = None,
) -> list[str]:
    """
    Unified interface: extract frames from clip info

    Args:
        video_path: Video file path
        clip: segment_video() Returned clip dict
        fps: Sampling frame rate
        backend: "decord" / "ffmpeg" / "auto"

    Returns:
        base64 List of encoded frames
    """
    start = clip["start_time"]
    end = clip["end_time"]

    if backend == "ffmpeg":
        return extract_clip_frames_ffmpeg(
            video_path, start, end, fps, max_frames=max_frames
        )
    elif backend == "decord":
        return extract_clip_frames_decord(
            video_path, start, end, fps, max_frames=max_frames
        )
    else:  # auto
        return extract_clip_frames_decord(
            video_path, start, end, fps, max_frames=max_frames
        )


# ==============================================================================
# Video clip concatenation
# ==============================================================================

def merge_clips(
    video_path: str,
    clip_indices: list[int],
    clips: list[dict],
    output_path: str,
    clip_duration: float = 5.0,
) -> bool:
    """
    Concatenate selected clips into a single video file

    Use ffmpeg concat demuxer or filter_complex to achieve lossless/near-lossless concatenation.

    Args:
        video_path: Source video path
        clip_indices: List of clip indices to concatenate
        clips: segment_video() Returned full clip list
        output_path: Output video path
        clip_duration: clip Duration (used for computing time intervals)

    Returns:
        Success status
    """
    if not clip_indices:
        print("  ⚠️  clip_indices Empty, skip concatenation")
        return False

    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    # Sort to maintain chronological order
    clip_indices = sorted(set(clip_indices))

    # Optimization check: if all clips are continuous, cut once with ffmpeg
    selected_clips = [c for c in clips if c["clip_num"] in clip_indices]
    if not selected_clips:
        print("  ⚠️  Specified clip not found, skip concatenation")
        return False

    # Check if contiguous
    is_continuous = all(
        selected_clips[i + 1]["clip_num"] == selected_clips[i]["clip_num"] + 1
        for i in range(len(selected_clips) - 1)
    )

    if is_continuous and len(selected_clips) > 0:
        # Continuous segments: single cut
        start = selected_clips[0]["start_time"]
        end = selected_clips[-1]["end_time"]
        return _ffmpeg_trim(video_path, start, end, output_path)
    else:
        # Non-contiguous segments: cut individually first, then concat
        return _ffmpeg_concat_segments(video_path, selected_clips, output_path)


def _ffmpeg_trim(
    video_path: str, start: float, end: float, output_path: str
) -> bool:
    """Cut a video segment with ffmpeg"""
    try:
        subprocess.run(
            [
                "ffmpeg", "-v", "quiet",
                "-ss", str(start),
                "-i", video_path,
                "-t", str(end - start),
                "-c", "copy",
                "-avoid_negative_ts", "make_zero",
                "-y", output_path,
            ],
            capture_output=True, check=True, timeout=120,
        )
        return True
    except Exception as e:
        # Fallback to re-encoding
        try:
            subprocess.run(
                [
                    "ffmpeg", "-v", "quiet",
                    "-ss", str(start),
                    "-i", video_path,
                    "-t", str(end - start),
                    "-c:v", "libx264", "-preset", "fast",
                    "-c:a", "aac",
                    "-y", output_path,
                ],
                capture_output=True, check=True, timeout=300,
            )
            return True
        except Exception as e2:
            print(f"  ❌ ffmpeg Trimming failed: {e2}")
            return False


def _ffmpeg_concat_segments(
    video_path: str, selected_clips: list[dict], output_path: str
) -> bool:
    """Use ffmpeg filter_complex to concatenate non-contiguous segments"""
    with tempfile.TemporaryDirectory() as tmpdir:
        segment_files = []

        # 1. Cut individually
        for i, clip in enumerate(selected_clips):
            seg_path = os.path.join(tmpdir, f"seg_{i:04d}.mp4")
            success = _ffmpeg_trim(
                video_path, clip["start_time"], clip["end_time"], seg_path
            )
            if success and os.path.exists(seg_path):
                segment_files.append(seg_path)

        if not segment_files:
            print("  ❌ 所有片段Trimming failed")
            return False

        if len(segment_files) == 1:
            # Only one segment, copy directly
            import shutil
            shutil.copy2(segment_files[0], output_path)
            return True

        # 2. Write concat file list
        list_path = os.path.join(tmpdir, "concat_list.txt")
        with open(list_path, "w") as f:
            for seg in segment_files:
                f.write(f"file '{seg}'\n")

        # 3. concat
        try:
            subprocess.run(
                [
                    "ffmpeg", "-v", "quiet",
                    "-f", "concat", "-safe", "0",
                    "-i", list_path,
                    "-c", "copy",
                    "-y", output_path,
                ],
                capture_output=True, check=True, timeout=120,
            )
            return True
        except Exception:
            # Fallback to re-encoding concat
            try:
                subprocess.run(
                    [
                        "ffmpeg", "-v", "quiet",
                        "-f", "concat", "-safe", "0",
                        "-i", list_path,
                        "-c:v", "libx264", "-preset", "fast",
                        "-c:a", "aac",
                        "-y", output_path,
                    ],
                    capture_output=True, check=True, timeout=300,
                )
                return True
            except Exception as e:
                print(f"  ❌ ffmpeg Concatenation failed: {e}")
                return False


# ==============================================================================
# Transcription text splitting
# ==============================================================================

def split_transcript_to_clips(
    full_text: str,
    num_clips: int,
    clip_ranges: list[dict] | None = None,
    total_duration: float | None = None,
) -> list[str]:
    """
    Split the transcription text across clips.

    When clip timing is available, align transcript slices by clip start/end ratios
    against the full video duration. Otherwise fall back to even sentence splits.

    Args:
        full_text: Full transcription text
        num_clips: clip Number
        clip_ranges: Optional clip dict list with start/end timestamps
        total_duration: Optional total video duration for ratio alignment

    Returns:
        List of text segments for each clip
    """
    if num_clips <= 0:
        return []
    if not full_text or not full_text.strip():
        return [""] * num_clips

    text = full_text.strip()

    # Split by sentences (supports Chinese and English periods, question marks, and exclamation marks)
    sentences = re.split(r'(?<=[。！？.!?])\s*', text)
    sentences = [s.strip() for s in sentences if s.strip()]

    if clip_ranges and len(clip_ranges) == num_clips:
        duration = total_duration
        if not duration or duration <= 0:
            duration = max(float(clip_ranges[-1].get("end_time", 0.0)), 0.0)

        if duration > 0:
            sentence_lengths = [len(s) + 1 for s in sentences]
            cumulative = [0]
            for slen in sentence_lengths:
                cumulative.append(cumulative[-1] + slen)
            total_chars = cumulative[-1]
            result = []
            for idx, clip in enumerate(clip_ranges):
                start_ratio = max(0.0, min(1.0, float(clip.get("start_time", 0.0)) / duration))
                end_ratio = max(start_ratio, min(1.0, float(clip.get("end_time", 0.0)) / duration))

                start_char = int(total_chars * start_ratio)
                end_char = int(total_chars * end_ratio)
                if idx == len(clip_ranges) - 1:
                    end_char = total_chars
                if end_char <= start_char:
                    end_char = min(total_chars, start_char + max(1, total_chars // max(1, num_clips)))

                start_idx = max(0, bisect.bisect_right(cumulative, start_char) - 1)
                end_idx = max(start_idx + 1, bisect.bisect_left(cumulative, end_char))
                result.append(" ".join(sentences[start_idx:end_idx]).strip())
            return result

    if len(sentences) <= num_clips:
        # If there are fewer sentences than clips, assign one sentence per clip and leave the rest empty
        result = [""] * num_clips
        for i, s in enumerate(sentences):
            result[i % num_clips] += s + " "
        return [r.strip() for r in result]

    # Distribute evenly by number of sentences
    sentences_per_clip = len(sentences) / num_clips
    result = []
    for i in range(num_clips):
        start_idx = int(i * sentences_per_clip)
        end_idx = int((i + 1) * sentences_per_clip)
        segment = " ".join(sentences[start_idx:end_idx])
        result.append(segment)

    return result


def merge_contiguous_clip_indices(clip_indices: list[int]) -> list[list[int]]:
    """Group sorted clip indices into contiguous spans."""
    if not clip_indices:
        return []

    spans: list[list[int]] = []
    current = [sorted(set(clip_indices))[0]]
    for idx in sorted(set(clip_indices))[1:]:
        if idx == current[-1] + 1:
            current.append(idx)
        else:
            spans.append(current)
            current = [idx]
    spans.append(current)
    return spans


def summarize_clip_spans(
    clip_indices: list[int],
    clips: list[dict],
    transcript_segments: list[str] | None = None,
) -> list[dict]:
    """Build merged span metadata for selected clip indices."""
    if not clip_indices:
        return []

    clip_by_num = {int(c["clip_num"]): c for c in clips}
    merged_spans = []
    for span in merge_contiguous_clip_indices(clip_indices):
        first = clip_by_num.get(span[0])
        last = clip_by_num.get(span[-1])
        if not first or not last:
            continue

        texts = []
        if transcript_segments:
            for idx in span:
                if 0 <= idx < len(transcript_segments):
                    seg = (transcript_segments[idx] or "").strip()
                    if seg:
                        texts.append(seg)

        merged_spans.append({
            "clip_nums": span,
            "clip_start": span[0],
            "clip_end": span[-1],
            "start_time": float(first.get("start_time", 0.0)),
            "end_time": float(last.get("end_time", first.get("end_time", 0.0))),
            "duration": float(last.get("end_time", 0.0)) - float(first.get("start_time", 0.0)),
            "transcript_text": re.sub(r"\s+", " ", " ".join(texts)).strip(),
        })

    return merged_spans


# ==============================================================================
# Batch processing tool
# ==============================================================================

def process_video_clips(
    video_path: str,
    clip_duration: float = 5.0,
    frame_fps: int = 1,
    frame_backend: str = "auto",
) -> dict:
    """
    对一个视频执行完整的分段 + Frame extraction

    Returns:
        {
            "video_path": str,
            "duration": float,
            "clips": [
                {
                    "clip_num": int,
                    "start_time": float,
                    "end_time": float,
                    "duration": float,
                    "frames_base64": [str, ...],
                    "num_frames": int,
                }
            ]
        }
    """
    duration = get_video_duration(video_path)
    clips = segment_video(video_path, clip_duration)

    result = {
        "video_path": video_path,
        "duration": duration,
        "clips": [],
    }

    for clip in clips:
        frames = extract_clip_frames(video_path, clip, frame_fps, frame_backend)
        clip_data = {
            **clip,
            "frames_base64": frames,
            "num_frames": len(frames),
        }
        result["clips"].append(clip_data)

    return result


def save_clip_metadata(
    video_path: str,
    clips: list[dict],
    output_path: str,
):
    """
    Save clip metadata (excluding base64 frame data)

    Args:
        video_path: Video path
        clips: clip List
        output_path: JSON Output path
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    metadata = {
        "video_path": video_path,
        "duration": get_video_duration(video_path),
        "clip_count": len(clips),
        "clips": [
            {k: v for k, v in clip.items() if k != "frames_base64"}
            for clip in clips
        ],
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python clip_processor.py <video_path> [clip_duration]")
        print("  Example: python clip_processor.py example.mp4 5")
        sys.exit(1)

    video_path = sys.argv[1]
    clip_dur = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0

    if not os.path.exists(video_path):
        print(f"❌ File does not exist: {video_path}")
        sys.exit(1)

    print(f"📹 Processing video: {video_path}")
    duration = get_video_duration(video_path)
    print(f"   Duration: {duration:.1f}s")

    clips = segment_video(video_path, clip_dur)
    print(f"   Number of clips: {len(clips)}")

    for clip in clips[:3]:
        print(f"   Clip {clip['clip_num']}: {clip['start_time']:.1f}s - {clip['end_time']:.1f}s")
        frames = extract_clip_frames(video_path, clip, fps=1)
        print(f"     Frames to extract: {len(frames)}")

    if len(clips) > 3:
        print(f"   ... Total {len(clips)} segments")
