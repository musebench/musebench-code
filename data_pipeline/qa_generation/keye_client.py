#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Keye-VL client for clip-level local video understanding.

This client supports two acceleration paths:
- `hf`: Hugging Face runtime with optional flash_attention_2
- `vllm`: vLLM runtime if the Keye environment provides it

To improve GPU utilization, clip requests are batched in a background worker.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Lock, Semaphore, Thread

from .config import QA_CATEGORY_CONFIGS


PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_KEYE_ROOT = PROJECT_DIR / "src" / "models" / "keye-1.5"
DEFAULT_KEYE_SITE_PACKAGES = (
    DEFAULT_KEYE_ROOT / ".conda-env" / "lib" / "python3.10" / "site-packages"
)
DEFAULT_KEYE_MODEL_DIR = DEFAULT_KEYE_ROOT / "Keye-VL-1_5-8B"


def _trim_clip_to_temp(video_path: str, clip: dict, output_path: str) -> None:
    """Export a short clip to a temporary mp4 for Keye video inference."""
    start = str(clip["start_time"])
    duration = str(max(float(clip["end_time"]) - float(clip["start_time"]), 0.5))

    try:
        subprocess.run(
            [
                "ffmpeg", "-v", "quiet",
                "-ss", start,
                "-i", video_path,
                "-t", duration,
                "-c", "copy",
                "-avoid_negative_ts", "make_zero",
                "-y", output_path,
            ],
            capture_output=True,
            check=True,
            timeout=120,
        )
        return
    except Exception:
        pass

    subprocess.run(
        [
            "ffmpeg", "-v", "quiet",
            "-ss", start,
            "-i", video_path,
            "-t", duration,
            "-c:v", "libx264",
            "-preset", "fast",
            "-c:a", "aac",
            "-y", output_path,
        ],
        capture_output=True,
        check=True,
        timeout=300,
    )


@dataclass
class _DescribeRequest:
    clip: dict
    category: str
    transcript_segment: str
    clip_path: str
    temp_dir: str
    done: Event = field(default_factory=Event)
    result: str = ""
    error: Exception | None = None


class KeyeClient:
    """Lazy-loaded Keye-VL runtime for short clip caption assistance."""

    def __init__(
        self,
        model_dir: str = str(DEFAULT_KEYE_MODEL_DIR),
        site_packages: str = str(DEFAULT_KEYE_SITE_PACKAGES),
        max_concurrency: int = 8,
        max_new_tokens: int = 256,
        temperature: float = 0.2,
        top_p: float = 0.95,
        clip_fps: float = 1.0,
        clip_max_frames: int = 16,
        disable_flash_attn: bool = False,
        backend: str = "hf",
        max_batch_size: int = 4,
        batch_wait_ms: int = 30,
        device: str | None = None,
    ):
        self.model_dir = model_dir
        self.site_packages = site_packages
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.clip_fps = clip_fps
        self.clip_max_frames = clip_max_frames
        self.disable_flash_attn = disable_flash_attn
        self.backend = backend
        self.max_concurrency = max(1, max_concurrency)
        self.max_batch_size = max(1, max_batch_size)
        self.batch_wait_ms = max(0, batch_wait_ms)
        self.device = device  # e.g. "cuda:0", "cuda:1", or None for auto

        self._load_lock = Lock()
        self._worker_lock = Lock()
        self._submit_gate = Semaphore(self.max_concurrency)
        self._runtime_ready = False
        self._request_queue: Queue[_DescribeRequest] = Queue()
        self._worker_thread: Thread | None = None

        self._torch = None
        self._processor = None
        self._model = None
        self._process_vision_info = None
        self._vllm_sampling_params = None
        self._hf_batching_supported = True

    def _ensure_runtime(self) -> None:
        if self._runtime_ready:
            return

        with self._load_lock:
            if self._runtime_ready:
                return

            if self.site_packages:
                site_packages_path = Path(self.site_packages)
                if not site_packages_path.exists():
                    raise FileNotFoundError(
                        f"Keye site-packages not found: {site_packages_path}"
                    )
                site_packages_str = str(site_packages_path)
                if site_packages_str not in sys.path:
                    sys.path.insert(0, site_packages_str)

            model_dir_path = Path(self.model_dir)
            if not model_dir_path.exists():
                raise FileNotFoundError(f"Keye model dir not found: {model_dir_path}")

            from keye_vl_utils import process_vision_info

            self._process_vision_info = process_vision_info

            if self.backend == "vllm":
                try:
                    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
                    os.environ.setdefault("VLLM_USE_V1", "0")
                    from transformers import AutoProcessor
                    from vllm import LLM, SamplingParams

                    self._processor = AutoProcessor.from_pretrained(
                        str(model_dir_path), trust_remote_code=True
                    )
                    vllm_kwargs = dict(
                        model=str(model_dir_path),
                        trust_remote_code=True,
                        gpu_memory_utilization=0.9,
                        max_num_seqs=max(self.max_batch_size, 8),
                        tensor_parallel_size=1,
                    )
                    if self.device:
                        # Extract GPU index from "cuda:N"
                        gpu_idx = self.device.split(":")[-1]
                        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_idx
                    self._model = LLM(**vllm_kwargs)
                    self._vllm_sampling_params = SamplingParams(
                        temperature=self.temperature,
                        top_p=self.top_p,
                        max_tokens=self.max_new_tokens,
                    )
                    self._runtime_ready = True
                    return
                except Exception as e:
                    print(f"[KeyeClient] vLLM unavailable for this Keye build, fallback to HF: {e}")
                    self.backend = "hf"

            if self.backend == "hf":
                import torch
                # Retry import to handle race condition between multiple KeyeClient instances
                for _attempt in range(3):
                    try:
                        from transformers import AutoModelForCausalLM, AutoProcessor
                        break
                    except ImportError:
                        import time as _t; _t.sleep(1)
                else:
                    from transformers import AutoModelForCausalLM, AutoProcessor

                if torch.cuda.is_available():
                    torch_dtype = torch.bfloat16
                    if self.device and self.device != "cuda:0":
                        # Non-primary GPU: load to CPU first, then move
                        device_map = None
                        target_device = self.device
                    else:
                        # Primary GPU or auto: use device_map
                        device_map = {"": self.device} if self.device else "auto"
                        target_device = None
                    attn_impl = None if self.disable_flash_attn else "flash_attention_2"
                else:
                    torch_dtype = torch.float32
                    device_map = None
                    target_device = None
                    attn_impl = None

                try:
                    model = AutoModelForCausalLM.from_pretrained(
                        str(model_dir_path),
                        torch_dtype=torch_dtype,
                        attn_implementation=attn_impl,
                        device_map=device_map,
                        trust_remote_code=True,
                    )
                except Exception as e:
                    err_text = str(e)
                    if attn_impl == "flash_attention_2" and "flash_attn" in err_text:
                        model = AutoModelForCausalLM.from_pretrained(
                            str(model_dir_path),
                            torch_dtype=torch_dtype,
                            attn_implementation=None,
                            device_map=device_map,
                            trust_remote_code=True,
                        )
                        self.disable_flash_attn = True
                    else:
                        raise

                if target_device:
                    model = model.to(target_device)
                model.eval()
                self._torch = torch
                self._processor = AutoProcessor.from_pretrained(
                    str(model_dir_path), trust_remote_code=True
                )
                self._model = model
            else:
                raise ValueError(f"Unsupported Keye backend: {self.backend}")

            self._runtime_ready = True

    def _ensure_worker(self) -> None:
        if self._worker_thread and self._worker_thread.is_alive():
            return

        with self._worker_lock:
            if self._worker_thread and self._worker_thread.is_alive():
                return
            self._worker_thread = Thread(
                target=self._worker_loop,
                name="keye-batch-worker",
                daemon=True,
            )
            self._worker_thread.start()

    @staticmethod
    def _clean_output_text(text: str) -> str:
        """Strip reasoning tags and normalize whitespace for downstream caption use."""
        cleaned = (text or "").strip()
        cleaned = re.sub(r"<analysis>.*?</analysis>", " ", cleaned, flags=re.DOTALL)
        cleaned = re.sub(r"<think>.*?</think>", " ", cleaned, flags=re.DOTALL)
        cleaned = re.sub(r"</?(analysis|think)>", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    @staticmethod
    def _build_prompt(category: str, transcript_segment: str) -> str:
        guidance = QA_CATEGORY_CONFIGS[category]["clip_description_category_guidance"]
        transcript_text = transcript_segment.strip() or "(No narration transcript for this clip)"
        return (
            "Describe this short video clip in natural English.\n"
            "Focus on directly observable visual evidence: scene content, camera/view changes, "
            "composition, motion, color/light, on-screen text, and any notable audiovisual-arts cues.\n"
            "Be concise but information-dense in no more than 2 short sentences. If uncertain, state uncertainty briefly.\n\n"
            f"Category guidance:\n{guidance}\n\n"
            f"Transcript context:\n{transcript_text}\n\n"
            "Return only the final caption in English, without reasoning or XML-like tags./no_think"
        )

    def _build_messages(self, clip_path: str, category: str, transcript_segment: str) -> list[dict]:
        prompt = self._build_prompt(category, transcript_segment)
        return [
            {
                "role": "user",
                "content": [
                    {
                        "type": "video",
                        "video": clip_path,
                        "fps": self.clip_fps,
                        "max_frames": self.clip_max_frames,
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ]

    def _run_batch_hf_once(self, requests: list[_DescribeRequest]) -> list[str]:
        messages_batch = [
            self._build_messages(req.clip_path, req.category, req.transcript_segment)
            for req in requests
        ]
        texts = [
            self._processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            for messages in messages_batch
        ]

        vision_info = self._process_vision_info(messages_batch)
        mm_processor_kwargs = {}
        if len(vision_info) == 3:
            image_inputs, video_inputs, mm_processor_kwargs = vision_info
        else:
            image_inputs, video_inputs = vision_info

        inputs = self._processor(
            text=texts,
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
            **mm_processor_kwargs,
        )

        if self._torch.cuda.is_available():
            inputs = inputs.to(self.device or "cuda")

        with self._torch.inference_mode():
            generated_ids = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=self.temperature > 0,
                temperature=self.temperature,
                top_p=self.top_p,
            )

        trimmed = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        return [
            self._clean_output_text(text)
            for text in self._processor.batch_decode(
                trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
        ]

    def _run_batch_hf(self, requests: list[_DescribeRequest]) -> list[str]:
        if not requests:
            return []

        if not self._hf_batching_supported or len(requests) == 1:
            outputs = []
            for req in requests:
                outputs.extend(self._run_batch_hf_once([req]))
            return outputs

        try:
            return self._run_batch_hf_once(requests)
        except ValueError as e:
            err_text = str(e)
            if "is not in list" not in err_text:
                raise

            print(
                "[KeyeClient] HF multi-clip batching is incompatible with this Keye build; "
                "falling back to sequential single-clip inference."
            )
            self._hf_batching_supported = False
            outputs = []
            for req in requests:
                outputs.extend(self._run_batch_hf_once([req]))
            return outputs

    def _run_batch_vllm(self, requests: list[_DescribeRequest]) -> list[str]:
        llm_inputs = []
        for req in requests:
            messages = self._build_messages(
                req.clip_path, req.category, req.transcript_segment
            )
            prompt = self._processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

            image_inputs, video_inputs, video_kwargs = self._process_vision_info(
                messages,
                return_video_kwargs=True,
            )

            mm_data = {}
            if image_inputs is not None:
                mm_data["image"] = image_inputs
            if video_inputs is not None:
                mm_data["video"] = video_inputs

            llm_inputs.append(
                {
                    "prompt": prompt,
                    "multi_modal_data": mm_data,
                    "mm_processor_kwargs": video_kwargs,
                }
            )

        outputs = self._model.generate(
            llm_inputs,
            sampling_params=self._vllm_sampling_params,
        )
        texts = []
        for output in outputs:
            if getattr(output, "outputs", None):
                texts.append(self._clean_output_text(output.outputs[0].text))
            else:
                texts.append("")
        return texts

    def _run_batch(self, requests: list[_DescribeRequest]) -> list[str]:
        if self.backend == "vllm":
            return self._run_batch_vllm(requests)
        return self._run_batch_hf(requests)

    def _worker_loop(self) -> None:
        while True:
            first = self._request_queue.get()
            batch = [first]

            while len(batch) < self.max_batch_size:
                try:
                    batch.append(
                        self._request_queue.get(timeout=self.batch_wait_ms / 1000.0)
                    )
                except Empty:
                    break

            try:
                outputs = self._run_batch(batch)
                for req, text in zip(batch, outputs):
                    req.result = text
                    req.done.set()
            except Exception as e:
                for req in batch:
                    req.error = e
                    req.done.set()

    def describe_clip(
        self,
        video_path: str,
        clip: dict,
        category: str,
        transcript_segment: str,
    ) -> str:
        self._ensure_runtime()
        self._ensure_worker()

        with self._submit_gate:
            temp_dir = tempfile.mkdtemp(prefix="keye_clip_")
            clip_path = os.path.join(temp_dir, f"clip_{clip['clip_num']:04d}.mp4")
            request = _DescribeRequest(
                clip=clip,
                category=category,
                transcript_segment=transcript_segment,
                clip_path=clip_path,
                temp_dir=temp_dir,
            )

            try:
                _trim_clip_to_temp(video_path, clip, clip_path)
                self._request_queue.put(request)
                request.done.wait()
                if request.error is not None:
                    raise request.error
                return request.result.strip()
            finally:
                shutil.rmtree(temp_dir, ignore_errors=True)
