#!/usr/bin/env python3
"""
Whisper Large V3 transcription using faster-whisper + BatchedInferencePipeline.
Drop-in replacement for whisper_transcribe_full_videos.py with better GPU utilization.

Uses float16 (no quantization) for accuracy parity with HF transformers.

Usage:
    python scripts/whisper_transcribe_faster.py --shard 4 --device-index 1 --batch-size 16
"""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path


def get_video_list(selection_path: str) -> list:
    sel = json.load(open(selection_path, encoding="utf-8"))
    videos = sel.get("videos", [])
    under_1h = sorted(
        [v for v in videos if v.get("duration_seconds", 0) <= 3600],
        key=lambda v: v.get("duration_seconds", 0),
    )
    over_1h = sorted(
        [v for v in videos if v.get("duration_seconds", 0) > 3600],
        key=lambda v: v.get("duration_seconds", 0),
    )
    return under_1h + over_1h


def assign_shard(videos, num_shards: int = 10) -> list:
    shards: list = [[] for _ in range(num_shards)]
    shard_dur = [0.0] * num_shards
    for v in videos:
        min_idx = shard_dur.index(min(shard_dur))
        shards[min_idx].append(v)
        shard_dur[min_idx] += v.get("duration_seconds", 0)
    return shards


def extract_audio(video_path: str, wav_path: str) -> bool:
    os.makedirs(os.path.dirname(wav_path), exist_ok=True)
    try:
        subprocess.run(
            ["ffmpeg", "-v", "quiet", "-y", "-i", video_path,
             "-ac", "1", "-ar", "16000", "-f", "wav", wav_path],
            check=True, timeout=600,
        )
        return True
    except Exception as e:
        print(f"  ⚠️  Audio extraction failed: {e}")
        return False


def _safe_name(video_id: str) -> str:
    encoded = video_id.encode("utf-8")
    if len(encoded) <= 200:
        return video_id
    while len(encoded) > 200:
        video_id = video_id[:-1]
        encoded = video_id.encode("utf-8")
    return video_id


def main():
    parser = argparse.ArgumentParser(description="faster-whisper transcription (sharded)")
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--num-shards", type=int, default=10)
    parser.add_argument("--device-index", type=int, default=0, help="CUDA device index")
    parser.add_argument("--batch-size", type=int, default=16, help="BatchedInferencePipeline batch size")
    parser.add_argument("--selection", default="logs/0407_keye_long/selection.json")
    parser.add_argument("--audio-cache", default="data/whisper_full/.audio_cache")
    parser.add_argument("--output-dir", default="data/whisper_full/transcripts")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--model-id", default="large-v3")
    args = parser.parse_args()

    # Load and shard
    print(f"Loading videos from {args.selection}...")
    all_videos = get_video_list(args.selection)
    shards = assign_shard(all_videos, args.num_shards)

    for si, shard in enumerate(shards):
        dur_h = sum(v.get("duration_seconds", 0) for v in shard) / 3600
        under = sum(1 for v in shard if v.get("duration_seconds", 0) <= 3600)
        over = sum(1 for v in shard if v.get("duration_seconds", 0) > 3600)
        marker = " <-- THIS" if si == args.shard else ""
        print(f"  Shard {si}: {len(shard)} videos ({dur_h:.1f}h) [<1h: {under}, >1h: {over}]{marker}")

    my_shard = shards[args.shard]
    my_dur = sum(v.get("duration_seconds", 0) for v in my_shard) / 3600
    print(f"\nThis shard ({args.shard}): {len(my_shard)} videos, {my_dur:.1f}h on cuda:{args.device_index}")

    if args.dry_run:
        return

    os.makedirs(args.audio_cache, exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)

    # Filter already done
    if args.skip_existing:
        before = len(my_shard)
        my_shard = [
            v for v in my_shard
            if not os.path.exists(
                os.path.join(args.output_dir, v["category"],
                             _safe_name(v["video_id"]) + "_whisper.json")
            )
        ]
        print(f"Skip-existing: {before} → {len(my_shard)} remaining")

    if not my_shard:
        print("Nothing to process.")
        return

    # Load faster-whisper
    from faster_whisper import WhisperModel, BatchedInferencePipeline

    print(f"Loading faster-whisper ({args.model_id}, float16) on cuda:{args.device_index}...")
    t0 = time.time()

    model = WhisperModel(
        args.model_id,
        device="cuda",
        device_index=args.device_index,
        compute_type="float16",
    )
    batched_model = BatchedInferencePipeline(model=model)
    print(f"Model loaded in {time.time() - t0:.1f}s")

    # Process
    total_audio = 0.0
    total_proc = 0.0
    success = 0
    failed = 0

    for idx, v in enumerate(my_shard):
        video_id = v["video_id"]
        category = v["category"]
        video_path = v["video_path"]
        duration = v.get("duration_seconds", 0)
        safe_name = _safe_name(video_id)

        out_path = os.path.join(args.output_dir, category, safe_name + "_whisper.json")
        if args.skip_existing and os.path.exists(out_path):
            continue

        wav_path = os.path.join(args.audio_cache, category, safe_name + ".wav")

        dur_str = f"{duration/60:.0f}min" if duration < 3600 else f"{duration/3600:.1f}h"
        print(f"\n[{idx+1}/{len(my_shard)}] {video_id[:60]} ({dur_str})")

        # Phase 1: Extract audio
        t_start = time.time()
        if not os.path.exists(wav_path):
            if not os.path.isfile(video_path):
                print(f"  ⚠️  Video not found: {video_path}")
                failed += 1
                continue
            print(f"  Extracting audio...")
            if not extract_audio(video_path, wav_path):
                failed += 1
                continue

        # Phase 2: Transcribe with BatchedInferencePipeline
        print(f"  Transcribing (batched, bs={args.batch_size})...")
        try:
            segments, info = batched_model.transcribe(
                wav_path,
                batch_size=args.batch_size,
                beam_size=5,
            )
            # Collect segments
            chunks = []
            text_parts = []
            for seg in segments:
                chunks.append({
                    "timestamp": [round(seg.start, 2), round(seg.end, 2)],
                    "text": seg.text,
                })
                text_parts.append(seg.text)

            t_elapsed = time.time() - t_start
            total_audio += duration
            total_proc += t_elapsed
            full_text = "".join(text_parts)

            # Save (same format as HF version)
            out_data = {
                "video_id": video_id,
                "category": category,
                "source": v.get("source", ""),
                "video_path": video_path,
                "audio_duration_seconds": round(duration, 2),
                "process_time_seconds": round(t_elapsed, 2),
                "text": full_text,
                "chunks": chunks,
                "shard": args.shard,
                "engine": "faster-whisper-batched",
            }
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(out_data, f, ensure_ascii=False, indent=2)

            success += 1
            rtf = t_elapsed / duration if duration > 0 else 0
            print(f"  ✅ {t_elapsed:.1f}s (RTF={rtf:.2f}x) | {len(chunks)} chunks | lang={info.language}")

            # Clean up wav
            if os.path.exists(wav_path):
                os.unlink(wav_path)

        except Exception as e:
            failed += 1
            t_elapsed = time.time() - t_start
            total_proc += t_elapsed
            print(f"  ❌ Failed ({t_elapsed:.1f}s): {e}")
            if os.path.exists(wav_path):
                os.unlink(wav_path)

    # Summary
    avg_rtf = total_proc / total_audio if total_audio > 0 else 0
    print(f"\n{'='*60}")
    print(f"  Shard {args.shard} Summary (cuda:{args.device_index}, faster-whisper batched)")
    print(f"  Success: {success}, Failed: {failed}")
    print(f"  Audio: {total_audio/3600:.1f}h, Process: {total_proc/3600:.1f}h")
    print(f"  RTF: {avg_rtf:.3f}x | 1h audio ≈ {avg_rtf*60:.1f}min")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
