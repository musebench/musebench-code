#!/usr/bin/env python3
"""
A/B comparison: HF transformers vs faster-whisper on the same 10 videos.
Both use whisper-large-v3, float16, on cuda:1.
"""
import json, os, subprocess, tempfile, time
from difflib import SequenceMatcher

DEVICE = "cuda:1"
DEVICE_INDEX = 1
NUM_VIDEOS = 10

# Pick 10 videos from selection (mix of durations, all must exist)
with open("logs/0407_keye_long/selection.json") as f:
    data = json.load(f)

candidates = [v for v in data["videos"] if os.path.exists(v["video_path"])]
# Pick spread: short, medium, long
candidates.sort(key=lambda v: v.get("duration_seconds", 0))
n = len(candidates)
# Evenly sample across duration range
indices = [int(i * n / NUM_VIDEOS) for i in range(NUM_VIDEOS)]
test_videos = [candidates[i] for i in indices]

print(f"=== Comparing HF transformers vs faster-whisper on {len(test_videos)} videos ===")
print(f"Duration range: {test_videos[0].get('duration_seconds',0)/60:.1f}min - {test_videos[-1].get('duration_seconds',0)/60:.1f}min\n")

# --- Extract all audio first ---
print("Extracting audio...")
audio_files = []
for v in test_videos:
    tmp = tempfile.mktemp(suffix=".wav", dir="/tmp")
    subprocess.run(
        ["ffmpeg", "-y", "-v", "quiet", "-i", v["video_path"],
         "-ac", "1", "-ar", "16000", "-f", "wav", tmp],
        capture_output=True, timeout=600
    )
    audio_files.append(tmp)
print(f"  {len(audio_files)} audio files extracted\n")

# --- Engine 1: HF transformers ---
print("=" * 60)
print("Loading HF transformers pipeline...")
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

hf_model = AutoModelForSpeechSeq2Seq.from_pretrained(
    "openai/whisper-large-v3",
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True,
    use_safetensors=True,
    attn_implementation="flash_attention_2",
)
hf_model.to(DEVICE)
processor = AutoProcessor.from_pretrained("openai/whisper-large-v3")
hf_pipe = pipeline(
    "automatic-speech-recognition",
    model=hf_model,
    tokenizer=processor.tokenizer,
    feature_extractor=processor.feature_extractor,
    max_new_tokens=128,
    chunk_length_s=30,
    batch_size=32,
    return_timestamps=True,
    torch_dtype=torch.float16,
    device=DEVICE,
)
print("HF model loaded.\n")

hf_results = []
for i, (v, wav) in enumerate(zip(test_videos, audio_files)):
    dur = v.get("duration_seconds", 0)
    t0 = time.time()
    result = hf_pipe(wav)
    elapsed = time.time() - t0
    text = result.get("text", "").strip()
    chunks = result.get("chunks", [])
    hf_results.append({"text": text, "chunks": len(chunks), "time": elapsed})
    print(f"  HF [{i+1}/{NUM_VIDEOS}] {v['video_id'][:45]} | {dur/60:.1f}min | {elapsed:.1f}s | {len(text)} chars")

# Free GPU memory
del hf_pipe, hf_model, processor
torch.cuda.empty_cache()
import gc; gc.collect()

# --- Engine 2: faster-whisper batched ---
print("\n" + "=" * 60)
print("Loading faster-whisper BatchedInferencePipeline...")
from faster_whisper import WhisperModel, BatchedInferencePipeline

fw_model = WhisperModel("large-v3", device="cuda", device_index=DEVICE_INDEX, compute_type="float16")
fw_pipe = BatchedInferencePipeline(model=fw_model)
print("faster-whisper model loaded.\n")

fw_results = []
for i, (v, wav) in enumerate(zip(test_videos, audio_files)):
    dur = v.get("duration_seconds", 0)
    t0 = time.time()
    segments, info = fw_pipe.transcribe(wav, batch_size=16, beam_size=5)
    text_parts = []
    chunk_count = 0
    for seg in segments:
        text_parts.append(seg.text)
        chunk_count += 1
    elapsed = time.time() - t0
    text = "".join(text_parts).strip()
    fw_results.append({"text": text, "chunks": chunk_count, "time": elapsed, "lang": info.language})
    print(f"  FW [{i+1}/{NUM_VIDEOS}] {v['video_id'][:45]} | {dur/60:.1f}min | {elapsed:.1f}s | {len(text)} chars | {info.language}")

# Cleanup audio
for wav in audio_files:
    os.remove(wav)

# --- Detailed comparison ---
print("\n" + "=" * 60)
print("DETAILED COMPARISON")
print("=" * 60)

similarities = []
for i, (v, hf, fw) in enumerate(zip(test_videos, hf_results, fw_results)):
    dur = v.get("duration_seconds", 0)
    vid = v["video_id"][:50]

    # Similarity on full text (cap at 5000 chars for speed)
    ratio = SequenceMatcher(None, hf["text"][:5000], fw["text"][:5000]).ratio()
    similarities.append(ratio)

    len_diff = len(fw["text"]) - len(hf["text"])
    speedup = hf["time"] / fw["time"] if fw["time"] > 0 else 0

    print(f"\n[{i+1}] {vid}")
    print(f"    Duration: {dur/60:.1f}min | HF: {hf['time']:.1f}s | FW: {fw['time']:.1f}s | Speedup: {speedup:.1f}x")
    print(f"    HF chars: {len(hf['text'])} | FW chars: {len(fw['text'])} (diff: {len_diff:+d})")
    print(f"    Similarity: {ratio:.1%}")
    if ratio < 0.8:
        print(f"    ⚠️  LOW SIMILARITY - showing first 200 chars:")
        print(f"    HF: {hf['text'][:200]}")
        print(f"    FW: {fw['text'][:200]}")

# Summary
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
avg_sim = sum(similarities) / len(similarities)
min_sim = min(similarities)
max_sim = max(similarities)
hf_total = sum(r["time"] for r in hf_results)
fw_total = sum(r["time"] for r in fw_results)
print(f"  Videos tested: {NUM_VIDEOS}")
print(f"  Avg similarity: {avg_sim:.1%}  (min: {min_sim:.1%}, max: {max_sim:.1%})")
print(f"  HF total time:  {hf_total:.1f}s")
print(f"  FW total time:  {fw_total:.1f}s")
print(f"  Overall speedup: {hf_total/fw_total:.1f}x")
print(f"  Low similarity (<80%): {sum(1 for s in similarities if s < 0.8)}/{NUM_VIDEOS}")
