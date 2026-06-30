#!/usr/bin/env python3
"""
Whisper Large V3 batch transcription for QA video clips.
Transcribes all video clips from QA output with timestamps.
Uses GPU 1 by default.

Usage:
    python scripts/whisper_transcribe_clips.py --device cuda:1
    python scripts/whisper_transcribe_clips.py --device cuda:1 --max-clips 10  # benchmark speed
"""
import argparse
import json
import glob
import os
import time
import subprocess

def get_audio_duration(video_path: str) -> float:
    """Get duration in seconds via ffprobe."""
    try:
        out = subprocess.check_output(
            ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", video_path],
            text=True, timeout=30
        ).strip()
        return float(out)
    except Exception:
        return 0.0


def collect_clips(qa_roots: list[str], qa_output_root: str) -> list[dict]:
    """Collect all video clips from QA files."""
    clips = {}
    for root in qa_roots:
        for qa_path in sorted(glob.glob(os.path.join(root, "**", "*_qa.json"), recursive=True)):
            try:
                data = json.load(open(qa_path, encoding="utf-8"))
            except Exception:
                continue
            category = data.get("category", "unknown")
            video_id = data.get("video_id", "")
            for qi, q in enumerate(data.get("questions", [])):
                vc = q.get("video_clip")
                if not vc or vc in clips:
                    continue
                # Try both qa roots
                full_path = None
                for r in qa_roots:
                    candidate = os.path.join(r, vc)
                    if os.path.isfile(candidate):
                        full_path = candidate
                        break
                if not full_path:
                    continue
                clips[vc] = {
                    "video_clip": vc,
                    "full_path": full_path,
                    "category": category,
                    "video_id": video_id,
                    "question_index": qi,
                }
    return list(clips.values())


def main():
    parser = argparse.ArgumentParser(description="Whisper Large V3 batch transcription")
    parser.add_argument("--device", default="cuda:1", help="GPU device")
    parser.add_argument("--batch-size", type=int, default=16, help="Whisper batch size")
    parser.add_argument("--max-clips", type=int, default=0, help="Max clips to process (0=all)")
    parser.add_argument("--output-dir", default="data/whisper_transcripts", help="Output directory")
    parser.add_argument("--qa-roots", nargs="+",
                        default=["data/gen_qa_clips", "data/gen_qa_clips_part2"],
                        help="QA output roots to scan")
    parser.add_argument("--skip-existing", action="store_true", help="Skip already transcribed")
    parser.add_argument("--model-id", default="openai/whisper-large-v3")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Collect clips
    print("Collecting clips...")
    clips = collect_clips(args.qa_roots, args.qa_roots[0])
    print(f"Found {len(clips)} unique video clips")

    if args.skip_existing:
        before = len(clips)
        clips = [c for c in clips if not os.path.exists(
            os.path.join(args.output_dir, c["video_clip"].replace(".mp4", "_whisper.json"))
        )]
        print(f"After skip-existing: {len(clips)} remaining (skipped {before - len(clips)})")

    if args.max_clips > 0:
        clips = clips[:args.max_clips]
    print(f"Processing {len(clips)} clips on {args.device}")

    # Load Whisper
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

    torch_dtype = torch.float16
    print(f"Loading Whisper model: {args.model_id} on {args.device}...")
    t0 = time.time()

    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        args.model_id,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
        use_safetensors=True,
        attn_implementation="flash_attention_2",
    )
    model.to(args.device)

    processor = AutoProcessor.from_pretrained(args.model_id)

    pipe = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        max_new_tokens=128,
        chunk_length_s=30,
        batch_size=args.batch_size,
        return_timestamps=True,
        torch_dtype=torch_dtype,
        device=args.device,
    )
    print(f"Model loaded in {time.time() - t0:.1f}s")

    # Process
    total_audio_duration = 0.0
    total_process_time = 0.0
    success = 0
    failed = 0

    for idx, clip in enumerate(clips):
        video_path = clip["full_path"]
        rel_path = clip["video_clip"]
        out_path = os.path.join(args.output_dir, rel_path.replace(".mp4", "_whisper.json"))

        if args.skip_existing and os.path.exists(out_path):
            continue

        audio_dur = get_audio_duration(video_path)
        total_audio_duration += audio_dur

        t_start = time.time()
        try:
            # Extract audio to wav first (Whisper pipeline needs audio format)
            import tempfile
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                wav_path = tmp.name
            subprocess.run(
                ["ffmpeg", "-v", "quiet", "-y", "-i", video_path,
                 "-ac", "1", "-ar", "16000", "-f", "wav", wav_path],
                check=True, timeout=120,
            )
            result = pipe(wav_path)
            os.unlink(wav_path)
            t_elapsed = time.time() - t_start
            total_process_time += t_elapsed

            # Save with timestamps
            out_data = {
                "video_clip": rel_path,
                "category": clip["category"],
                "video_id": clip["video_id"],
                "audio_duration_seconds": round(audio_dur, 2),
                "process_time_seconds": round(t_elapsed, 2),
                "text": result.get("text", ""),
                "chunks": result.get("chunks", []),
            }
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(out_data, f, ensure_ascii=False, indent=2)
            success += 1

            rtf = t_elapsed / audio_dur if audio_dur > 0 else 0
            print(
                f"  [{idx+1}/{len(clips)}] {audio_dur:.1f}s audio → {t_elapsed:.1f}s proc "
                f"(RTF={rtf:.2f}x) | {rel_path[:60]}"
            )
        except Exception as e:
            failed += 1
            t_elapsed = time.time() - t_start
            total_process_time += t_elapsed
            # Clean up temp wav if exists
            if 'wav_path' in dir() and os.path.exists(wav_path):
                os.unlink(wav_path)
            print(f"  [{idx+1}/{len(clips)}] FAILED ({t_elapsed:.1f}s): {e} | {rel_path[:60]}")

    # Summary
    avg_rtf = total_process_time / total_audio_duration if total_audio_duration > 0 else 0
    time_per_hour = avg_rtf * 3600  # seconds to process 1 hour of audio
    print(f"\n{'='*60}")
    print(f"  Whisper Transcription Summary")
    print(f"  Device: {args.device}")
    print(f"  Clips: {success} success, {failed} failed")
    print(f"  Total audio: {total_audio_duration:.0f}s ({total_audio_duration/3600:.2f}h)")
    print(f"  Total process time: {total_process_time:.0f}s ({total_process_time/3600:.2f}h)")
    print(f"  Average RTF: {avg_rtf:.3f}x (1x = real-time)")
    print(f"  Time to process 1 hour of audio: {time_per_hour:.0f}s ({time_per_hour/60:.1f}min)")
    print(f"{'='*60}")

    # Save summary
    summary = {
        "device": args.device,
        "model": args.model_id,
        "batch_size": args.batch_size,
        "clips_success": success,
        "clips_failed": failed,
        "total_audio_seconds": round(total_audio_duration, 1),
        "total_process_seconds": round(total_process_time, 1),
        "average_rtf": round(avg_rtf, 4),
        "seconds_per_hour_audio": round(time_per_hour, 1),
    }
    summary_path = os.path.join(args.output_dir, "whisper_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
