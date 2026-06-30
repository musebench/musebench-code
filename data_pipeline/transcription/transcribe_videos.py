#!/usr/bin/env python3
"""
Bulk video transcription script that uses Fun-ASR-Nano to transcribe video audio.
Two-stage pipeline: 1) high-thread parallel audio extraction 2) sequential or multi-process inference transcription.
Outputs scalable JSON files.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import time
import subprocess
import hashlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from src.project_paths import AUDIO_CACHE_ROOT, DATA_ROOT, TRANSCRIPTS_ROOT


# Default paths
DEFAULT_VIDEO_ROOT = str(DATA_ROOT)
DEFAULT_OUTPUT_ROOT = str(TRANSCRIPTS_ROOT)
DEFAULT_AUDIO_CACHE = str(AUDIO_CACHE_ROOT)
MODEL_DIR = "FunAudioLLM/Fun-ASR-Nano-2512"
REMOTE_CODE_PATH = str(Path(__file__).resolve().parents[1] / "models" / "Fun-ASR" / "model.py")


def get_duration_from_wav(wav_path: str) -> float:
    """Estimate duration (seconds) from the size of a 16kHz/16bit/mono PCM WAV file"""
    try:
        size = os.path.getsize(wav_path)
        return max(0, (size - 44)) / 32000.0  # 44-byte WAV header, 32000 bytes/s
    except OSError:
        return -1


def audio_cache_path(video_path: str, cache_dir: str) -> str:
    """Generate a deterministic audio cache path based on the video path"""
    h = hashlib.md5(video_path.encode()).hexdigest()[:12]
    name = Path(video_path).stem[:60]  # Truncate to avoid overly long paths
    return os.path.join(cache_dir, f"{name}_{h}.wav")


def extract_audio(video_path: str, audio_path: str) -> bool:
    """Extract audio to WAV using ffmpeg"""
    try:
        subprocess.run(
            ["ffmpeg", "-i", video_path, "-vn", "-acodec", "pcm_s16le",
             "-ar", "16000", "-ac", "1", "-y", audio_path],
            capture_output=True, check=True, timeout=300
        )
        return True
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError) as e:
        print(f"  [Error] Failed to extract audio from {os.path.basename(video_path)}: {e}")
        return False


def build_output_path(video_path: str, video_root: str, output_root: str) -> str:
    """Generate the matching JSON output path while preserving the directory structure"""
    rel = os.path.relpath(video_path, video_root)
    json_name = os.path.splitext(rel)[0] + ".json"
    return os.path.join(output_root, json_name)


def make_transcript_json(
    video_path: str,
    source: str,
    category: str,
    text: str,
    model_name: str,
    language: str,
) -> dict:
    """Build an extensible transcription JSON structure"""
    return {
        "video_id": Path(video_path).stem,
        "source": source,
        "category": category,
        "video_path": video_path,
        "transcription": {
            "model": model_name,
            "text": text,
            "language": language,
            "created_at": datetime.now(timezone.utc).isoformat(),
        },
        "metadata": {},
    }


def collect_videos(video_root: str) -> list[dict]:
    """Scan all video files and return a list of (path, source, category) tuples"""
    videos = []
    source_dirs = {
        "bilibili": ["bilibili_videos", "bilibili"],
        "youtube": ["youtube_videos", "youtube"],
    }
    for source, candidates in source_dirs.items():
        base = next((os.path.join(video_root, candidate) for candidate in candidates if os.path.isdir(os.path.join(video_root, candidate))), None)
        if base is None:
            continue
        if not os.path.isdir(base):
            continue
        for category in sorted(os.listdir(base)):
            cat_dir = os.path.join(base, category)
            if not os.path.isdir(cat_dir):
                continue
            for fname in sorted(os.listdir(cat_dir)):
                if fname.startswith("._") or not fname.lower().endswith(".mp4"):
                    continue
                videos.append({
                    "path": os.path.join(cat_dir, fname),
                    "source": source,
                    "category": category,
                })
    return videos


def collect_audio_files(audio_dir: str) -> list[dict]:
    """Recursively scan the audio directory for .wav files to build a structure compatible with collect_videos"""
    items = []
    for root, _dirs, files in os.walk(audio_dir):
        for fname in sorted(files):
            if fname.startswith("._") or not fname.lower().endswith(".wav"):
                continue
            fpath = os.path.join(root, fname)
            items.append({
                "path": fpath,
                "source": "audio_dir",
                "category": "unknown",
                "audio_path": fpath,
            })
    items.sort(key=lambda x: x["path"])
    return items


def _patch_qwen3_compat():
    """Map qwen3 to qwen2 for compatibility (transformers<=4.46 does not recognize qwen3)"""
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    if "qwen3" in CONFIG_MAPPING:
        return
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING

    class Qwen3Config(Qwen2Config):
        model_type = "qwen3"

    CONFIG_MAPPING.register("qwen3", Qwen3Config)
    MODEL_FOR_CAUSAL_LM_MAPPING.register(Qwen3Config, Qwen2ForCausalLM)


def init_model(
    device: str,
    backend: str = "funasr",
    whisper_model: str = "openai/whisper-small",
    whisper_chunk_length_s: float = 30.0,
    whisper_batch_size: int = 8,
):
    """Initialize ASR model backend."""
    if backend == "whisper":
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

        device_index = parse_cuda_index(device)
        pipe_device = device_index if device.startswith("cuda") else -1
        dtype = torch.float16 if device.startswith("cuda") else torch.float32

        print(f"Loading Whisper model {whisper_model} (device={device}) ...")
        whisper = AutoModelForSpeechSeq2Seq.from_pretrained(
            whisper_model,
            torch_dtype=dtype,
            use_safetensors=True,
        )
        if device.startswith("cuda"):
            whisper.to(device)
        processor = AutoProcessor.from_pretrained(whisper_model)
        asr_pipe = pipeline(
            "automatic-speech-recognition",
            model=whisper,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
            torch_dtype=dtype,
            device=pipe_device,
        )
        print("Whisper model loaded")
        return {
            "_backend": "whisper",
            "pipe": asr_pipe,
            "chunk_length_s": float(whisper_chunk_length_s),
            "batch_size": max(1, int(whisper_batch_size)),
        }

    """Initialize the Fun-ASR-Nano model"""
    import importlib

    _patch_qwen3_compat()

    # Manually register the FunASRNano class (funasr 1.3.x has issues resolving remote_code paths)
    fun_asr_dir = os.path.dirname(REMOTE_CODE_PATH)
    if fun_asr_dir not in sys.path:
        sys.path.insert(0, fun_asr_dir)
    importlib.import_module("model")

    from funasr import AutoModel

    print(f"Loading model {MODEL_DIR} (device={device}) ...")
    model = AutoModel(
        model=MODEL_DIR,
        trust_remote_code=True,
        vad_model="fsmn-vad",
        vad_kwargs={"max_single_segment_time": 60000},
        disable_update=True,
        remote_code=REMOTE_CODE_PATH,
        device=device,
        hub="hf",
    )
    print("Model loaded")
    return model


def transcribe_one(model, audio_path: str, language: str = "auto") -> str:
    """Transcribe a single audio file"""
    if isinstance(model, dict) and model.get("_backend") == "whisper":
        res = model["pipe"](
            audio_path,
            chunk_length_s=model["chunk_length_s"],
            batch_size=model["batch_size"],
            return_timestamps=False,
        )
        if isinstance(res, dict):
            return (res.get("text") or "").strip()
        return ""

    res = model.generate(
        input=[audio_path],
        cache={},
        batch_size=1,
        language=language,
        itn=True,
    )
    if res and len(res) > 0:
        return res[0].get("text", "")
    return ""


def transcribe_batch(model, audio_paths: list[str], language: str = "auto") -> list[str]:
    """Transcribe a batch of audio files"""
    if not audio_paths:
        return []
    if isinstance(model, dict) and model.get("_backend") == "whisper":
        res = model["pipe"](
            audio_paths,
            chunk_length_s=model["chunk_length_s"],
            batch_size=model["batch_size"],
            return_timestamps=False,
        )
        if isinstance(res, dict):
            res = [res]
        texts = []
        for item in (res or []):
            if isinstance(item, dict):
                texts.append((item.get("text") or "").strip())
            else:
                texts.append("")
        if len(texts) < len(audio_paths):
            texts.extend([""] * (len(audio_paths) - len(texts)))
        return texts[:len(audio_paths)]

    res = model.generate(
        input=audio_paths,
        cache={},
        batch_size=len(audio_paths),
        language=language,
        itn=True,
    )
    texts = []
    for item in (res or []):
        texts.append((item or {}).get("text", ""))
    if len(texts) < len(audio_paths):
        texts.extend([""] * (len(audio_paths) - len(texts)))
    return texts[:len(audio_paths)]


def detect_language(source: str) -> str:
    """Infer the primary language based on the source"""
    if source == "bilibili":
        return "Chinese"
    return "auto"


def parse_cuda_index(device: str) -> int | None:
    """Parse GPU index from device string like cuda:0"""
    if not device or not device.startswith("cuda"):
        return None
    if ":" in device:
        suffix = device.split(":", 1)[1]
        if suffix.isdigit():
            return int(suffix)
        return None
    return 0


def query_gpu_stats(gpu_index: int | None) -> dict | None:
    """Read instantaneous GPU utilization and memory usage via nvidia-smi"""
    if gpu_index is None:
        return None
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={gpu_index}",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2,
        ).strip()
        util_str, mem_used_str, mem_total_str = [x.strip() for x in out.split(",")]
        return {
            "gpu_util": int(util_str),
            "mem_used_mb": int(mem_used_str),
            "mem_total_mb": int(mem_total_str),
        }
    except Exception:
        return None


def parse_args():
    parser = argparse.ArgumentParser(description="Batch video transcription (Fun-ASR-Nano) - two-stage pipeline")
    parser.add_argument("--video-root", default=DEFAULT_VIDEO_ROOT,
                        help="Video root directory")
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT,
                        help="JSON output root")
    parser.add_argument("--audio-cache", default=DEFAULT_AUDIO_CACHE,
                        help="Audio cache directory (stage 1 extraction results)")
    parser.add_argument("--device", default=None,
                        help="Inference device (cuda:0 / mps / cpu), default auto-detect")
    parser.add_argument("--category", default=None,
                        help="Process only specified categories")
    parser.add_argument("--source", default=None, choices=["bilibili", "youtube"],
                        help="Process only specified sources")
    parser.add_argument("--skip-existing", action="store_true", default=True,
                        help="Skip videos that already have JSON output (enabled by default)")
    parser.add_argument("--no-skip-existing", action="store_false", dest="skip_existing",
                        help="Do not skip existing JSON; re-transcribe")
    parser.add_argument("--limit", type=int, default=0,
                        help="Process up to N videos (0=unlimited)")
    parser.add_argument("--extract-workers", type=int, default=16,
                        help="Stage 1: number of parallel threads for audio extraction (default 16)")
    parser.add_argument("--phase", default="all", choices=["all", "extract", "transcribe"],
                        help="Run only the specified stage: extract=audio extraction, transcribe=inference, all=both")
    parser.add_argument("--max-duration", type=int, default=0,
                        help="Skip videos longer than N seconds (0=unlimited)")
    parser.add_argument("--clean-cache", action="store_true",
                        help="Clean up audio cache after transcription")
    parser.add_argument("--transcribe-workers", type=int, default=1,
                        help="Number of parallel inference workers (default 1=sequential; >1 loads a separate model per worker)")
    parser.add_argument("--audio-dir", default=None,
                        help="Audio-dir mode: skip video scanning and process WAV files directly")
    parser.add_argument("--shard", type=int, default=0,
                        help="Shard index (0-based); use with --num-shards")
    parser.add_argument("--num-shards", type=int, default=1,
                        help="Total number of shards (default 1=no sharding)")
    parser.add_argument("--batch-size", type=int, default=0,
                        help="ASR inference batch size (0=auto; GPU defaults to larger batch)")
    parser.add_argument("--max-batch-size", type=int, default=64,
                        help="Upper bound for adaptive batch size (default 64)")
    parser.add_argument("--auto-tune-batch", action="store_true", default=True,
                        help="Auto increase/decrease batch size based on GPU utilization and OOM")
    parser.add_argument("--no-auto-tune-batch", action="store_false", dest="auto_tune_batch",
                        help="Disable adaptive batch tuning")
    parser.add_argument("--target-gpu-util", type=int, default=90,
                        help="Target GPU utilization percentage for adaptive tuning (default 90)")
    parser.add_argument("--report-interval", type=int, default=10,
                        help="Seconds between throughput/GPU progress logs (default 10)")
    parser.add_argument("--window-seconds", type=int, default=300,
                        help="Rolling throughput window in seconds (default 300=5 minutes)")
    parser.add_argument("--stop-after-seconds", type=int, default=0,
                        help="Stop inference after N seconds per worker (0=run all items)")
    parser.add_argument("--asr-backend", default="funasr", choices=["funasr", "whisper"],
                        help="ASR backend to use (default funasr)")
    parser.add_argument("--whisper-model", default="openai/whisper-small",
                        help="Whisper model id when --asr-backend whisper")
    parser.add_argument("--whisper-chunk-length-s", type=float, default=30.0,
                        help="Whisper chunk length in seconds (default 30)")
    parser.add_argument("--whisper-infer-batch-size", type=int, default=8,
                        help="Whisper pipeline inference batch size (default 8)")
    return parser.parse_args()


def phase_extract(videos: list[dict], cache_dir: str, workers: int) -> dict[str, str]:
    """Stage 1: extract all audio using many threads"""
    os.makedirs(cache_dir, exist_ok=True)
    total = len(videos)
    print(f"\n{'='*50}")
    print(f"Stage 1: audio extraction ({workers} threads, {total} videos)")
    print(f"Cache directory: {cache_dir}")
    print(f"{'='*50}")

    # Build a task list while skipping cached entries
    tasks = []
    cached = {}
    for v in videos:
        ap = audio_cache_path(v["path"], cache_dir)
        if os.path.exists(ap) and os.path.getsize(ap) > 0:
            cached[v["path"]] = ap
        else:
            tasks.append((v["path"], ap))

    if cached:
        print(f"Found {len(cached)} cached audio files, skipping")

    if not tasks:
        print("All audio extraction complete")
        return cached

    print(f"Need to extract {len(tasks)} audio files...")
    t0 = time.time()
    ok_count, fail_count = 0, 0

    def _do_extract(item):
        vp, ap = item
        return vp, ap, extract_audio(vp, ap)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_do_extract, t): t for t in tasks}
        for fut in as_completed(futures):
            vp, ap, ok = fut.result()
            if ok:
                cached[vp] = ap
                ok_count += 1
            else:
                fail_count += 1
                if os.path.exists(ap):
                    os.unlink(ap)
            done = ok_count + fail_count
            if done % 50 == 0 or done == len(tasks):
                elapsed = time.time() - t0
                speed = done / elapsed * 3600 if elapsed > 0 else 0
                print(f"  Extraction progress: {done}/{len(tasks)} (success {ok_count} fail {fail_count}) {speed:.0f}/h")

    elapsed = time.time() - t0
    print(f"Stage 1 complete: success {ok_count}, fail {fail_count}, elapsed {elapsed:.0f}s")
    return cached


def _detect_device(args) -> str:
    """Automatically detect inference device"""
    if args.device:
        return args.device
    import torch
    if torch.cuda.is_available():
        return "cuda:0"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _initial_batch_size(device: str, user_batch_size: int, max_batch_size: int) -> int:
    """Choose initial batch size based on device and user override"""
    if user_batch_size > 0:
        return max(1, min(user_batch_size, max_batch_size))
    if device.startswith("cuda"):
        return max(1, min(16, max_batch_size))
    return 1


def _worker_transcribe(worker_id: int, items: list[dict], device: str,
                       output_root: str, video_root: str,
                       clean_cache: bool, omp_threads: int,
                       batch_size_arg: int, max_batch_size: int,
                       auto_tune_batch: bool, target_gpu_util: int,
                       report_interval: int, window_seconds: int,
                       stop_after_seconds: int,
                       asr_backend: str,
                       whisper_model: str,
                       whisper_chunk_length_s: float,
                       whisper_infer_batch_size: int) -> dict:
    """Multiprocessing worker: load the model independently and transcribe the assigned subset"""
    os.environ["OMP_NUM_THREADS"] = str(omp_threads)
    os.environ["MKL_NUM_THREADS"] = str(omp_threads)
    import torch
    torch.set_num_threads(omp_threads)

    is_cuda = device.startswith("cuda")
    gpu_index = parse_cuda_index(device)
    batch_size = _initial_batch_size(device, batch_size_arg, max_batch_size)
    print(
        f"[Worker-{worker_id}] Starting, assigned {len(items)} audio files, "
        f"OMP_THREADS={omp_threads}, device={device}, batch={batch_size}"
    )
    model = init_model(
        device,
        backend=asr_backend,
        whisper_model=whisper_model,
        whisper_chunk_length_s=whisper_chunk_length_s,
        whisper_batch_size=whisper_infer_batch_size,
    )

    success, fail = 0, 0
    t0 = time.time()
    first_window_success = 0
    window = deque()
    gpu_utils = []
    last_report = 0.0
    i = 0

    while i < len(items):
        if stop_after_seconds > 0 and (time.time() - t0) >= stop_after_seconds:
            print(f"[Worker-{worker_id}] Reached stop_after_seconds={stop_after_seconds}, stopping early")
            break
        remaining = len(items) - i
        requested = min(batch_size, remaining)
        first = items[i]
        language = detect_language(first["source"])

        same_lang = 1
        while same_lang < requested and i + same_lang < len(items):
            if detect_language(items[i + same_lang]["source"]) != language:
                break
            same_lang += 1
        take = max(1, same_lang)

        batch_items = items[i:i + take]
        audio_paths = [
            (v.get("audio_path") or audio_cache_path(v["path"], ""))
            for v in batch_items
        ]

        try:
            texts = transcribe_batch(model, audio_paths, language)
        except Exception as e:
            msg = str(e).lower()
            is_oom = "out of memory" in msg or "cuda out of memory" in msg
            if is_cuda and is_oom and take > 1:
                new_batch = max(1, take // 2)
                batch_size = min(batch_size, new_batch)
                print(
                    f"[Worker-{worker_id}] CUDA OOM at batch={take}, reduce batch -> {batch_size} and retry"
                )
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                continue

            if take > 1:
                batch_size = 1
                print(
                    f"[Worker-{worker_id}] Batch error at batch={take}, fallback to batch=1 and retry: {e}"
                )
                continue

            v = batch_items[0]
            print(f"[Worker-{worker_id}] Error on {os.path.basename(v['path'])}: {e}")
            fail += 1
            i += 1
            continue

        now = time.time()
        for v, text in zip(batch_items, texts):
            video_path = v["path"]
            source = v["source"]
            category = v["category"]
            ap = v.get("audio_path") or audio_cache_path(video_path, "")
            out_path = build_output_path(video_path, video_root, output_root)

            result = make_transcript_json(
                video_path=video_path,
                source=source,
                category=category,
                text=text,
                model_name=MODEL_DIR,
                language=language,
            )

            try:
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(result, f, ensure_ascii=False, indent=2)
                success += 1
                if clean_cache and os.path.exists(ap):
                    os.unlink(ap)
                if now - t0 <= window_seconds:
                    first_window_success += 1
                window.append(now)
            except Exception as e:
                print(f"[Worker-{worker_id}] Failed to write output for {os.path.basename(video_path)}: {e}")
                fail += 1

        while window and now - window[0] > window_seconds:
            window.popleft()

        i += len(batch_items)

        gpu_stats = None
        if is_cuda:
            gpu_stats = query_gpu_stats(gpu_index)
            if gpu_stats is not None:
                gpu_utils.append(gpu_stats["gpu_util"])
                if auto_tune_batch and batch_size < max_batch_size and gpu_stats["gpu_util"] < target_gpu_util:
                    inc = max(1, batch_size // 4)
                    batch_size = min(max_batch_size, batch_size + inc)

        if now - last_report >= max(1, report_interval) or i >= len(items):
            elapsed = now - t0
            speed = success / elapsed * 3600 if elapsed > 0 else 0
            window_spm = len(window) * 60.0 / window_seconds if window_seconds > 0 else 0.0
            line = (
                f"[Worker-{worker_id}] {i}/{len(items)} "
                f"(success {success} fail {fail}) {speed:.0f}/h "
                f"window[{window_seconds}s]={len(window)} ({window_spm:.1f}/min) "
                f"batch={batch_size}"
            )
            if gpu_stats is not None:
                line += (
                    f" gpu={gpu_stats['gpu_util']}% "
                    f"mem={gpu_stats['mem_used_mb']}/{gpu_stats['mem_total_mb']}MB"
                )
            print(line)
            last_report = now

    elapsed = time.time() - t0
    avg_gpu = mean(gpu_utils) if gpu_utils else 0.0
    print(
        f"[Worker-{worker_id}] Done: success {success}, fail {fail}, "
        f"elapsed {elapsed/3600:.1f}h, first_{window_seconds}s={first_window_success}, "
        f"avg_gpu={avg_gpu:.1f}%"
    )
    return {
        "success": success,
        "fail": fail,
        "first_window_success": first_window_success,
        "gpu_utils": gpu_utils,
    }


def phase_transcribe(videos: list[dict], audio_map: dict[str, str],
                     args) -> tuple[int, int]:
    """Stage 2: model inference (supports multiprocessing)"""
    # Filter out entries without audio; audio-dir mode already embeds audio_path
    ready = []
    for v in videos:
        ap = v.get("audio_path") or audio_map.get(v["path"])
        if ap:
            v = dict(v, audio_path=ap)
            ready.append(v)
    ready.sort(key=lambda x: detect_language(x["source"]))

    total = len(ready)
    workers = max(1, args.transcribe_workers)
    print(f"\n{'='*50}")
    print(f"Stage 2: model inference ({total} audio files, {workers} workers)")
    print(f"{'='*50}")

    if not ready:
        print("No audio files to transcribe")
        return 0, 0

    device = _detect_device(args)
    if device.startswith("cuda"):
        print(
            f"Using GPU device={device}, target_gpu_util={args.target_gpu_util}%, "
            f"batch_size={'auto' if args.batch_size <= 0 else args.batch_size}, "
            f"max_batch_size={args.max_batch_size}, auto_tune={args.auto_tune_batch}"
        )
    if device.startswith("cuda") and workers > 1:
        print("[Warn] Multiple workers on one GPU can reduce throughput; prefer --transcribe-workers 1 with larger batch")
    cpu_count = os.cpu_count() or 1
    omp_threads = max(1, cpu_count // workers)

    if workers <= 1:
        # Single process: run in the main process
        os.environ["OMP_NUM_THREADS"] = str(omp_threads)
        os.environ["MKL_NUM_THREADS"] = str(omp_threads)
        import torch
        torch.set_num_threads(omp_threads)
        info = _worker_transcribe(
            0, ready, device, args.output_root, args.video_root,
            args.clean_cache, omp_threads,
            args.batch_size, args.max_batch_size,
            args.auto_tune_batch, args.target_gpu_util,
            args.report_interval, args.window_seconds,
            args.stop_after_seconds,
            args.asr_backend,
            args.whisper_model,
            args.whisper_chunk_length_s,
            args.whisper_infer_batch_size,
        )
        total_success = info.get("success", 0)
        total_fail = info.get("fail", 0)
        if args.window_seconds > 0:
            first_window = info.get("first_window_success", 0)
            spm = first_window * 60.0 / args.window_seconds
            print(
                f"Throughput summary: first_{args.window_seconds}s={first_window} samples "
                f"({spm:.1f} samples/min)"
            )
        gpu_utils = info.get("gpu_utils", [])
        if gpu_utils:
            print(
                f"GPU summary: avg_util={mean(gpu_utils):.1f}% "
                f"(target {args.target_gpu_util}%)"
            )
        return total_success, total_fail

    # Multiprocessing: divide tasks evenly, spawn mode
    chunks = [[] for _ in range(workers)]
    for i, v in enumerate(ready):
        chunks[i % workers].append(v)
    chunks = [c for c in chunks if c]  # Remove empty chunks

    ctx = multiprocessing.get_context("spawn")
    pool = ctx.Pool(len(chunks))
    results = []
    for wid, chunk in enumerate(chunks):
        r = pool.apply_async(
            _worker_transcribe,
            (wid, chunk, device, args.output_root, args.video_root,
             args.clean_cache, omp_threads,
             args.batch_size, args.max_batch_size,
             args.auto_tune_batch, args.target_gpu_util,
             args.report_interval, args.window_seconds,
             args.stop_after_seconds,
             args.asr_backend,
             args.whisper_model,
             args.whisper_chunk_length_s,
             args.whisper_infer_batch_size),
        )
        results.append(r)
    pool.close()
    pool.join()

    total_success, total_fail = 0, 0
    total_first_window_success = 0
    merged_gpu_utils = []
    for r in results:
        info = r.get()
        total_success += info.get("success", 0)
        total_fail += info.get("fail", 0)
        total_first_window_success += info.get("first_window_success", 0)
        merged_gpu_utils.extend(info.get("gpu_utils", []))

    print(f"\nMultiprocessing summary: success {total_success}, fail {total_fail}")
    if args.window_seconds > 0:
        spm = total_first_window_success * 60.0 / args.window_seconds
        print(
            f"Throughput summary: first_{args.window_seconds}s={total_first_window_success} samples "
            f"({spm:.1f} samples/min)"
        )
    if merged_gpu_utils:
        print(
            f"GPU summary: avg_util={mean(merged_gpu_utils):.1f}% "
            f"(target {args.target_gpu_util}%)"
        )
    return total_success, total_fail


def main():
    args = parse_args()

    # --audio-dir mode: directly scan the audio directory, skipping video scanning and extraction
    if args.audio_dir:
        audio_dir = os.path.abspath(args.audio_dir)
        videos = collect_audio_files(audio_dir)
        print(f"Audio-dir mode: found {len(videos)} WAV files in {audio_dir}")

        if args.skip_existing:
            before = len(videos)
            videos = [
                v for v in videos
                if not os.path.exists(
                    build_output_path(v["path"], audio_dir, args.output_root)
                )
            ]
            skipped = before - len(videos)
            if skipped:
                print(f"Skipping {skipped} already transcribed audio files")

        if args.limit > 0:
            videos = videos[:args.limit]

        if args.num_shards > 1:
            videos = videos[args.shard::args.num_shards]
            print(f"Shard {args.shard}/{args.num_shards}: {len(videos)} audio files in this shard")

        if not videos:
            print("No audio files to transcribe")
            return

        # In audio-dir mode, set video_root to audio_dir for output path calculations
        args.video_root = audio_dir
        t_total = time.time()
        success, fail = phase_transcribe(videos, {}, args)
        elapsed = time.time() - t_total
        print(f"\n{'='*50}")
        print(f"All done: success {success}, fail {fail}, total time {elapsed/3600:.1f}h")
        return

    # Regular mode: collect videos
    videos = collect_videos(args.video_root)
    print(f"Found {len(videos)} video files")

    if args.source:
        videos = [v for v in videos if v["source"] == args.source]
    if args.category:
        videos = [v for v in videos if v["category"] == args.category]

    if args.max_duration > 0:
        before = len(videos)
        filtered = []
        for v in videos:
            wav = audio_cache_path(v["path"], args.audio_cache)
            dur = get_duration_from_wav(wav)
            if dur < 0:
                filtered.append(v)
            elif dur <= args.max_duration:
                filtered.append(v)
        videos = filtered
        skipped_dur = before - len(videos)
        if skipped_dur:
            print(f"Skipped {skipped_dur} videos longer than {args.max_duration}s")

    if args.skip_existing:
        before = len(videos)
        videos = [
            v for v in videos
            if not os.path.exists(build_output_path(v["path"], args.video_root, args.output_root))
        ]
        skipped = before - len(videos)
        if skipped:
            print(f"Skipped {skipped} already transcribed videos")

    if args.limit > 0:
        videos = videos[:args.limit]

    if args.num_shards > 1:
        videos = videos[args.shard::args.num_shards]
        print(f"Shard {args.shard}/{args.num_shards}: {len(videos)} videos")

    if not videos:
        print("No videos to transcribe")
        return

    total = len(videos)
    print(f"Will process {total} videos (mode: {args.phase})")
    t_total = time.time()

    if args.phase in ("all", "extract"):
        audio_map = phase_extract(videos, args.audio_cache, args.extract_workers)
    else:
        audio_map = {}
        for v in videos:
            ap = audio_cache_path(v["path"], args.audio_cache)
            if os.path.exists(ap) and os.path.getsize(ap) > 0:
                audio_map[v["path"]] = ap
        print(f"Loaded {len(audio_map)} cached audio files")

    if args.phase in ("all", "transcribe"):
        success, fail = phase_transcribe(videos, audio_map, args)
    else:
        success, fail = 0, 0
        print("\nExtract-only mode: skipping inference stage")

    elapsed = time.time() - t_total
    print(f"\n{'='*50}")
    print(f"All done: success {success}, fail {fail}, total time {elapsed/3600:.1f}h")


if __name__ == "__main__":
    main()
