#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Re-scrape videos from data_tracking records and organize outputs into data/.

Features:
1. Read canonical IDs from repo-local data_tracking/.
2. Download raw files into data/{youtube,bilibili}_videos/<category>/.
3. Create organized symlinks under data/videos/<platform>/<category>/.
4. Mirror successful completion records into data/tracking/.
5. Add jitter, throttling, retries, archive files, and batch pauses to reduce blocks.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable

import requests


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_TRACKING_ROOT = REPO_ROOT / "data_tracking"
DATA_ROOT = Path(os.environ.get("AUDIOVISUAL_BENCH_DATA_ROOT", str(REPO_ROOT / "data")))
RAW_ROOTS = {
    "bilibili": DATA_ROOT / "bilibili_videos",
    "youtube": DATA_ROOT / "youtube_videos",
}
VIDEOS_ROOT = DATA_ROOT / "videos"
TRACKING_ROOT = DATA_ROOT / "tracking"
LOG_PATH = REPO_ROOT / "re_scrape.log"

USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:123.0) Gecko/20100101 Firefox/123.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.3 Safari/605.1.15",
    "Mozilla/5.0 (X11; Linux x86_64; rv:122.0) Gecko/20100101 Firefox/122.0",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36 Edg/123.0.0.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36",
]


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("re_scrape")


def random_delay(min_s: float = 2.0, max_s: float = 8.0) -> float:
    duration = random.uniform(min_s, max_s)
    time.sleep(duration)
    return duration


def batch_pause(batch_num: int, pause_min: float = 15.0, pause_max: float = 30.0) -> None:
    duration = random.uniform(pause_min, pause_max)
    log.info("[Batch %s] pause %.1fs", batch_num, duration)
    time.sleep(duration)


def sanitize_filename(text: str, fallback: str) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    cleaned = re.sub(r'[\\/:*?"<>|]', "_", cleaned)
    cleaned = cleaned.rstrip(". ")
    if not cleaned:
        return fallback
    return cleaned[:160]


def exact_line_membership(path: Path, value: str) -> bool:
    if not path.exists():
        return False
    with path.open("r", encoding="utf-8") as handle:
        return any(line.strip() == value for line in handle)


def append_unique_line(path: Path, value: str, lock: threading.Lock) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with lock:
        if exact_line_membership(path, value):
            return
        with path.open("a", encoding="utf-8") as handle:
            handle.write(f"{value}\n")


def resolve_data_root(path_str: str) -> Path:
    root = Path(path_str).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def can_connect_tcp(host: str, port: int, timeout_s: float) -> tuple[bool, str]:
    try:
        addrinfos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        return False, f"dns_error={exc}"

    errors: list[str] = []
    for family, socktype, proto, _, sockaddr in addrinfos:
        sock = socket.socket(family, socktype, proto)
        sock.settimeout(timeout_s)
        try:
            sock.connect(sockaddr)
            return True, "ok"
        except OSError as exc:
            errors.append(str(exc))
        finally:
            sock.close()

    tail = "; ".join(errors[:3]) if errors else "connect_failed"
    return False, tail


def youtube_connectivity_probe(timeout_s: float) -> tuple[bool, str]:
    probes = ["www.youtube.com", "youtubei.googleapis.com"]
    detail: list[str] = []
    for host in probes:
        ok, reason = can_connect_tcp(host, 443, timeout_s)
        detail.append(f"{host}:{reason}")
        if ok:
            return True, " | ".join(detail)
    return False, " | ".join(detail)


class BaseOrganizer:
    def __init__(self, platform: str, category: str, data_root: Path):
        self.platform = platform
        self.category = category
        self.data_root = data_root
        self.raw_dir = RAW_ROOTS[platform].parent / RAW_ROOTS[platform].name / category
        self.organized_dir = data_root / "videos" / platform / category
        self.metadata_dir = self.organized_dir / ".metadata"
        self.lock = threading.Lock()
        self.stats_lock = threading.Lock()
        self.organized_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_dir.mkdir(parents=True, exist_ok=True)

    def organize(
        self,
        source_id: str,
        raw_path: Path,
        title: str,
        extra: dict,
    ) -> None:
        safe_title = sanitize_filename(title, source_id)
        organized_name = f"{source_id}__{safe_title}{raw_path.suffix.lower()}"
        organized_path = self.organized_dir / organized_name
        metadata_path = self.metadata_dir / f"{source_id}.json"

        if organized_path.exists() or organized_path.is_symlink():
            organized_path.unlink()
        organized_path.symlink_to(raw_path.resolve())

        payload = {
            "source_id": source_id,
            "title": title,
            "platform": self.platform,
            "category": self.category,
            "raw_path": str(raw_path.resolve()),
            "organized_path": str(organized_path),
            "downloaded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        payload.update(extra)
        metadata_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


class BilibiliReScraper(BaseOrganizer):
    BATCH_SIZE = 20

    def __init__(self, data_root: Path, category: str, max_workers: int, retry_failed_passes: int):
        super().__init__("bilibili", category, data_root)
        self.raw_dir = data_root / "bilibili_videos" / category
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.max_workers = max(1, max_workers)
        self.retry_failed_passes = max(0, retry_failed_passes)
        self.thread_local = threading.local()
        self.stats = {"success": 0, "skip": 0, "fail": 0}
        self.local_archive = self.raw_dir / ".re_downloaded_bvids.txt"
        self.mirror_tracking = data_root / "tracking" / "bilibili" / category / "downloaded_bvids.txt"

    def _new_session(self) -> requests.Session:
        session = requests.Session()
        session.headers.update(
            {
                "User-Agent": random.choice(USER_AGENTS),
                "Referer": "https://www.bilibili.com",
                "Accept": "*/*",
                "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
                "Accept-Encoding": "gzip, deflate, br",
                "Origin": "https://www.bilibili.com",
            }
        )
        return session

    def _get_session(self) -> requests.Session:
        session = getattr(self.thread_local, "session", None)
        if session is None:
            session = self._new_session()
            self.thread_local.session = session
        return session

    def _refresh_session(self) -> None:
        session = getattr(self.thread_local, "session", None)
        if session is not None:
            session.close()
        self.thread_local.session = self._new_session()
        log.info("[Bilibili/%s] refreshed session for thread %s", self.category, threading.get_ident())

    def _bump_stat(self, key: str) -> None:
        with self.stats_lock:
            self.stats[key] += 1

    def _record_success(self, bvid: str) -> None:
        append_unique_line(self.local_archive, bvid, self.lock)
        append_unique_line(self.mirror_tracking, bvid, self.lock)

    def _lookup_raw_file(self, bvid: str) -> Path | None:
        matches = sorted(self.raw_dir.glob(f"{bvid}__*.mp4"))
        return matches[0] if matches else None

    def _already_done(self, bvid: str) -> bool:
        raw_path = self._lookup_raw_file(bvid)
        metadata_path = self.metadata_dir / f"{bvid}.json"
        return raw_path is not None and metadata_path.exists()

    def _request_json(self, url: str, retries: int = 4) -> dict:
        last_error: Exception | None = None
        for attempt in range(1, retries + 1):
            try:
                response = self._get_session().get(url, timeout=20)
                response.raise_for_status()
                payload = response.json()
                if payload.get("code") != 0:
                    raise RuntimeError(payload.get("message") or "unknown bilibili api error")
                return payload
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if attempt == retries:
                    break
                sleep_s = min(20.0, attempt * random.uniform(2.0, 5.0))
                log.warning("[Bilibili/%s] request failed (attempt %s/%s): %s", self.category, attempt, retries, exc)
                time.sleep(sleep_s)
                if attempt % 2 == 0:
                    self._refresh_session()
        raise RuntimeError(f"bilibili request failed after retries: {last_error}")

    def get_video_info(self, bvid: str) -> dict:
        payload = self._request_json(f"https://api.bilibili.com/x/web-interface/view?bvid={bvid}")
        data = payload["data"]
        return {
            "bvid": data["bvid"],
            "title": data["title"],
            "cid": data["cid"],
            "duration": data["duration"],
            "owner": data["owner"]["name"],
        }

    def get_download_url(self, bvid: str, cid: int, quality: int = 64) -> tuple[str, str]:
        payload = self._request_json(
            f"https://api.bilibili.com/x/player/playurl?bvid={bvid}&cid={cid}&qn={quality}&fnval=16"
        )
        dash = payload["data"]["dash"]
        return dash["video"][0]["baseUrl"], dash["audio"][0]["baseUrl"]

    def download_stream(self, url: str, out_path: Path) -> None:
        for attempt in range(1, 5):
            try:
                with self._get_session().get(url, stream=True, timeout=180) as response:
                    response.raise_for_status()
                    with out_path.open("wb") as handle:
                        for chunk in response.iter_content(chunk_size=65536):
                            if chunk:
                                handle.write(chunk)
                return
            except Exception as exc:  # noqa: BLE001
                out_path.unlink(missing_ok=True)
                if attempt == 4:
                    raise RuntimeError(f"download stream failed: {exc}") from exc
                time.sleep(attempt * random.uniform(1.5, 4.0))

    @staticmethod
    def merge_av(video_path: Path, audio_path: Path, output_path: Path) -> None:
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-i",
            str(audio_path),
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            str(output_path),
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        video_path.unlink(missing_ok=True)
        audio_path.unlink(missing_ok=True)

    def download_one(self, bvid: str, idx: int, total: int) -> bool:
        if self._already_done(bvid):
            log.info("[B站 %s/%s] %s already organized, skip", idx, total, bvid)
            self._bump_stat("skip")
            self._record_success(bvid)
            return False

        try:
            info = self.get_video_info(bvid)
            safe_title = sanitize_filename(info["title"], bvid)
            output_path = self.raw_dir / f"{bvid}__{safe_title}.mp4"
            if output_path.exists():
                self.organize(
                    source_id=bvid,
                    raw_path=output_path,
                    title=info["title"],
                    extra={"duration": info["duration"], "owner": info["owner"]},
                )
                self._record_success(bvid)
                self._bump_stat("skip")
                log.info("[B站 %s/%s] %s raw file exists, organized", idx, total, bvid)
                return False

            random_delay(1.0, 3.5)
            video_url, audio_url = self.get_download_url(bvid, info["cid"], quality=64)
            v_tmp = self.raw_dir / f"{bvid}__{safe_title}.video.m4s"
            a_tmp = self.raw_dir / f"{bvid}__{safe_title}.audio.m4s"

            self.download_stream(video_url, v_tmp)
            random_delay(0.8, 2.2)
            self.download_stream(audio_url, a_tmp)
            self.merge_av(v_tmp, a_tmp, output_path)

            self.organize(
                source_id=bvid,
                raw_path=output_path,
                title=info["title"],
                extra={"duration": info["duration"], "owner": info["owner"]},
            )
            self._record_success(bvid)
            self._bump_stat("success")
            log.info("[B站 %s/%s] ✓ %s %s", idx, total, bvid, info["title"][:60])
            return True
        except Exception as exc:  # noqa: BLE001
            self._bump_stat("fail")
            log.warning("[B站 %s/%s] ✗ %s %s", idx, total, bvid, exc)
            return False

    def _run_pass(self, bvids: list[str], total: int, pass_label: str) -> list[str]:
        failed: list[str] = []
        if not bvids:
            return failed

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_map = {
                executor.submit(self.download_one, bvid, idx, total): bvid
                for idx, bvid in enumerate(bvids, 1)
            }
            done_count = 0
            for future in as_completed(future_map):
                bvid = future_map[future]
                ok = False
                try:
                    ok = future.result()
                except Exception as exc:  # noqa: BLE001
                    log.warning("[Bilibili/%s] unexpected worker error for %s: %s", self.category, bvid, exc)
                if not ok and not self._already_done(bvid):
                    failed.append(bvid)
                done_count += 1
                if done_count % self.BATCH_SIZE == 0 and done_count < len(bvids):
                    log.info("[Bilibili/%s] %s progress %s/%s", self.category, pass_label, done_count, len(bvids))
                    batch_pause(done_count // self.BATCH_SIZE, pause_min=18.0, pause_max=35.0)
        return failed

    def run(self, bvids: list[str]) -> None:
        total = len(bvids)
        log.info(
            "[Bilibili/%s] start total=%s workers=%s retry_failed_passes=%s",
            self.category,
            total,
            self.max_workers,
            self.retry_failed_passes,
        )
        failed = self._run_pass(bvids, total, "pass0")
        for retry_idx in range(1, self.retry_failed_passes + 1):
            if not failed:
                break
            log.info("[Bilibili/%s] retry pass %s start failed=%s", self.category, retry_idx, len(failed))
            batch_pause(retry_idx, pause_min=30.0, pause_max=60.0)
            failed = self._run_pass(failed, len(failed), f"retry{retry_idx}")
        if failed:
            log.warning("[Bilibili/%s] remaining failed after retries=%s", self.category, len(failed))
        log.info(
            "[Bilibili/%s] done success=%s skip=%s fail=%s",
            self.category,
            self.stats["success"],
            self.stats["skip"],
            self.stats["fail"],
        )


class YouTubeReScraper(BaseOrganizer):
    BATCH_SIZE = 18
    RATE_LIMIT_PATTERNS = (
        "rate-limited by youtube",
        "current session has been rate-limited",
        "http error 429",
        "too many requests",
        "sign in to confirm you\u2019re not a bot",
        "sign in to confirm you're not a bot",
    )
    _rate_limit_lock = threading.Lock()
    _rate_limit_until_monotonic = 0.0

    def __init__(
        self,
        data_root: Path,
        category: str,
        max_workers: int,
        retry_failed_passes: int,
        proxy: str | None,
        socket_timeout: int,
        job_timeout: int,
        force_ipv4: bool,
        yt_dlp_bin: str,
        extractor_args: str | None,
        cookies: str | None,
        cookies_from_browser: str | None,
        js_runtimes: str | None,
        limit_rate: str,
        throttled_rate: str,
        sleep_interval: str,
        max_sleep_interval: str,
        rate_limit_cooldown: int,
        rate_limit_max_attempts: int,
        defer_after_failures: int,
        include_deferred: bool,
    ):
        super().__init__("youtube", category, data_root)
        self.raw_dir = data_root / "youtube_videos" / category
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.max_workers = max(1, max_workers)
        self.retry_failed_passes = max(0, retry_failed_passes)
        self.proxy = proxy or None
        self.socket_timeout = max(5, socket_timeout)
        self.job_timeout = max(60, job_timeout)
        self.force_ipv4 = force_ipv4
        self.yt_dlp_bin = yt_dlp_bin
        self.extractor_args = extractor_args or None
        self.cookies = cookies or None
        self.cookies_from_browser = cookies_from_browser or None
        self.js_runtimes = js_runtimes or None
        self.limit_rate = limit_rate
        self.throttled_rate = throttled_rate
        self.sleep_interval = sleep_interval
        self.max_sleep_interval = max_sleep_interval
        self.rate_limit_cooldown = max(120, int(rate_limit_cooldown))
        self.rate_limit_max_attempts = max(1, int(rate_limit_max_attempts))
        self.defer_after_failures = max(0, int(defer_after_failures))
        self.include_deferred = include_deferred
        self.stats = {"success": 0, "skip": 0, "fail": 0}
        self.local_archive = self.raw_dir / ".re_downloaded_ids.txt"
        self.yt_dlp_archive = self.raw_dir / ".yt_dlp_archive.txt"
        self.mirror_tracking = data_root / "tracking" / "youtube" / category / "downloaded_video_ids.txt"
        self.fail_counts_path = self.raw_dir / ".fail_counts.tsv"
        self.deferred_ids_path = self.raw_dir / ".deferred_video_ids.txt"
        self.fail_count_lock = threading.Lock()
        self.fail_counts = self._load_fail_counts()
        self.deferred_ids = self._load_deferred_ids()

    def _bump_stat(self, key: str) -> None:
        with self.stats_lock:
            self.stats[key] += 1

    def _stats_snapshot(self) -> tuple[int, int, int]:
        with self.stats_lock:
            return (
                int(self.stats.get("success", 0)),
                int(self.stats.get("skip", 0)),
                int(self.stats.get("fail", 0)),
            )

    def _lookup_raw_file(self, video_id: str) -> Path | None:
        matches = sorted(self.raw_dir.glob(f"{video_id}__*.mp4"))
        return matches[0] if matches else None

    def _already_done(self, video_id: str) -> bool:
        raw_path = self._lookup_raw_file(video_id)
        metadata_path = self.metadata_dir / f"{video_id}.json"
        return raw_path is not None and metadata_path.exists()

    def _record_success(self, video_id: str) -> None:
        append_unique_line(self.local_archive, video_id, self.lock)
        append_unique_line(self.mirror_tracking, video_id, self.lock)
        self._clear_failure_state(video_id)

    def _load_fail_counts(self) -> dict[str, int]:
        result: dict[str, int] = {}
        if not self.fail_counts_path.exists():
            return result
        for line in self.fail_counts_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            parts = line.split("\t", 1)
            if len(parts) != 2:
                continue
            vid, cnt_s = parts
            try:
                cnt = int(cnt_s)
            except ValueError:
                continue
            if cnt > 0:
                result[vid] = cnt
        return result

    def _persist_fail_counts(self) -> None:
        self.fail_counts_path.parent.mkdir(parents=True, exist_ok=True)
        payload = "".join(f"{vid}\t{cnt}\n" for vid, cnt in sorted(self.fail_counts.items()) if cnt > 0)
        self.fail_counts_path.write_text(payload, encoding="utf-8")

    def _load_deferred_ids(self) -> set[str]:
        if not self.deferred_ids_path.exists():
            return set()
        return {line.strip() for line in self.deferred_ids_path.read_text(encoding="utf-8").splitlines() if line.strip()}

    def _persist_deferred_ids(self) -> None:
        self.deferred_ids_path.parent.mkdir(parents=True, exist_ok=True)
        payload = "".join(f"{vid}\n" for vid in sorted(self.deferred_ids))
        self.deferred_ids_path.write_text(payload, encoding="utf-8")

    def _clear_failure_state(self, video_id: str) -> None:
        with self.fail_count_lock:
            changed = False
            if video_id in self.fail_counts:
                self.fail_counts.pop(video_id, None)
                changed = True
            if video_id in self.deferred_ids:
                self.deferred_ids.discard(video_id)
                changed = True
            if changed:
                self._persist_fail_counts()
                self._persist_deferred_ids()

    def _note_failure(self, video_id: str) -> tuple[int, bool]:
        with self.fail_count_lock:
            cnt = int(self.fail_counts.get(video_id, 0)) + 1
            self.fail_counts[video_id] = cnt
            should_defer = self.defer_after_failures > 0 and cnt > self.defer_after_failures
            if should_defer:
                self.deferred_ids.add(video_id)
            self._persist_fail_counts()
            if should_defer:
                self._persist_deferred_ids()
            return cnt, should_defer

    def _is_deferred(self, video_id: str) -> bool:
        with self.fail_count_lock:
            return video_id in self.deferred_ids

    def _extract_raw_file(self, video_id: str) -> Path | None:
        matches = sorted(self.raw_dir.glob(f"{video_id}__*.mp4"))
        if matches:
            return matches[0]
        more = sorted(self.raw_dir.glob(f"{video_id}__*"))
        return more[0] if more else None

    def _is_rate_limited_error(self, text: str) -> bool:
        lowered = text.lower()
        return any(pattern in lowered for pattern in self.RATE_LIMIT_PATTERNS)

    def _extend_global_cooldown(self, idx: int, total: int, video_id: str, err_text: str) -> float:
        extra = random.randint(0, max(60, self.rate_limit_cooldown // 2))
        cooldown = self.rate_limit_cooldown + extra
        with self._rate_limit_lock:
            now = time.monotonic()
            target = now + cooldown
            if target > self._rate_limit_until_monotonic:
                self._rate_limit_until_monotonic = target
            wait_s = max(0.0, self._rate_limit_until_monotonic - now)
        err_tail = err_text.strip()[-260:].replace("\n", " ")
        log.warning(
            "[YT %s/%s] ⚠ %s hit YouTube rate-limit, enter global cooldown %.1fs; detail=%s",
            idx,
            total,
            video_id,
            wait_s,
            err_tail,
        )
        return wait_s

    def _wait_global_cooldown(self, idx: int, total: int, video_id: str) -> bool:
        with self._rate_limit_lock:
            wait_s = max(0.0, self._rate_limit_until_monotonic - time.monotonic())
        if wait_s <= 0:
            return True
        max_wait_s = max(25.0, min(90.0, self.rate_limit_cooldown / 8.0))
        if wait_s > max_wait_s:
            log.info(
                "[YT %s/%s] cooldown %.1fs too long for %s, defer to scheduler",
                idx,
                total,
                wait_s,
                video_id,
            )
            return False
        log.info("[YT %s/%s] cooldown active for %s, waiting %.1fs", idx, total, video_id, wait_s)
        time.sleep(wait_s)
        return True

    def download_one(self, video_id: str, idx: int, total: int) -> bool:
        if self._already_done(video_id):
            log.info("[YT %s/%s] %s already organized, skip", idx, total, video_id)
            self._bump_stat("skip")
            self._record_success(video_id)
            return False

        existing = self._extract_raw_file(video_id)
        if existing is not None:
            self.organize(source_id=video_id, raw_path=existing, title=existing.stem.split("__", 1)[-1], extra={})
            self._record_success(video_id)
            self._bump_stat("skip")
            log.info("[YT %s/%s] %s raw file exists, organized", idx, total, video_id)
            return False

        url = f"https://www.youtube.com/watch?v={video_id}"
        output_template = str(self.raw_dir / f"{video_id}__%(title).160B.%(ext)s")
        fmt = (
            "best[height<=720][vcodec!=none][acodec!=none]"
            "/best[height<=720]"
            "/bestvideo[height<=720][filesize<500M]+bestaudio[filesize<100M]"
            "/bestvideo[height<=720]+bestaudio"
            "/best"
        )
        cmd = [
            self.yt_dlp_bin,
            "--format",
            fmt,
            "--merge-output-format",
            "mp4",
            "--output",
            output_template,
            "--no-playlist",
            "--retries",
            "2",
            "--fragment-retries",
            "2",
            "--extractor-retries",
            "1",
            "--retry-sleep",
            "exp=1:4",
            "--sleep-interval",
            self.sleep_interval,
            "--max-sleep-interval",
            self.max_sleep_interval,
            "--sleep-requests",
            "1",
            "--concurrent-fragments",
            "1",
            "--limit-rate",
            self.limit_rate,
            "--throttled-rate",
            self.throttled_rate,
            "--socket-timeout",
            str(self.socket_timeout),
            "--user-agent",
            random.choice(USER_AGENTS),
            "--add-header",
            f"Accept-Language:en-US,en;q=0.9",
            "--download-archive",
            str(self.yt_dlp_archive),
            "--print",
            "after_move:filepath",
            "--no-check-certificates",
            url,
        ]
        if self.js_runtimes:
            cmd.extend(["--js-runtimes", self.js_runtimes])
        if self.extractor_args:
            cmd.extend(["--extractor-args", self.extractor_args])
        if self.cookies:
            cmd.extend(["--cookies", self.cookies])
        if self.cookies_from_browser:
            cmd.extend(["--cookies-from-browser", self.cookies_from_browser])
        if self.force_ipv4:
            cmd.append("--force-ipv4")
        if self.proxy:
            cmd.extend(["--proxy", self.proxy])

        last_err = ""
        for attempt in range(1, self.rate_limit_max_attempts + 1):
            try:
                if not self._wait_global_cooldown(idx, total, video_id):
                    return False
                random_delay(1.5 + attempt * 0.3, 4.5 + attempt * 0.8)
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    start_new_session=True,
                )
                try:
                    stdout, stderr = proc.communicate(timeout=self.job_timeout)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        stdout, stderr = proc.communicate(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        stdout, stderr = proc.communicate()
                    last_err = f"timeout after {self.job_timeout}s"
                    if attempt < self.rate_limit_max_attempts:
                        time.sleep(random.uniform(8.0, 20.0))
                        continue
                    fail_count, deferred = self._note_failure(video_id)
                    self._bump_stat("fail")
                    if deferred:
                        log.info(
                            "[YT %s/%s] ↷ %s fail_count=%s exceeds threshold=%s, defer to final batch",
                            idx,
                            total,
                            video_id,
                            fail_count,
                            self.defer_after_failures,
                        )
                    log.warning("[YT %s/%s] ✗ %s %s", idx, total, video_id, last_err)
                    return False

                if proc.returncode != 0:
                    err_text = (stderr or stdout or "").strip()
                    err_tail = err_text[-500:]
                    last_err = err_tail
                    if self._is_rate_limited_error(err_text):
                        self._extend_global_cooldown(idx, total, video_id, err_text)
                        if attempt < self.rate_limit_max_attempts:
                            continue
                    fail_count, deferred = self._note_failure(video_id)
                    self._bump_stat("fail")
                    if deferred:
                        log.info(
                            "[YT %s/%s] ↷ %s fail_count=%s exceeds threshold=%s, defer to final batch",
                            idx,
                            total,
                            video_id,
                            fail_count,
                            self.defer_after_failures,
                        )
                    log.warning("[YT %s/%s] ✗ %s %s", idx, total, video_id, err_tail)
                    return False

                raw_path = self._extract_raw_file(video_id)
                if raw_path is None:
                    last_err = "file not found after download"
                    if attempt < self.rate_limit_max_attempts:
                        time.sleep(random.uniform(3.0, 9.0))
                        continue
                    fail_count, deferred = self._note_failure(video_id)
                    self._bump_stat("fail")
                    if deferred:
                        log.info(
                            "[YT %s/%s] ↷ %s fail_count=%s exceeds threshold=%s, defer to final batch",
                            idx,
                            total,
                            video_id,
                            fail_count,
                            self.defer_after_failures,
                        )
                    log.warning("[YT %s/%s] ✗ %s file not found after download", idx, total, video_id)
                    return False

                title = raw_path.stem.split("__", 1)[-1]
                self.organize(source_id=video_id, raw_path=raw_path, title=title, extra={})
                self._record_success(video_id)
                self._bump_stat("success")
                log.info("[YT %s/%s] ✓ %s %s", idx, total, video_id, title[:60])
                return True
            except Exception as exc:  # noqa: BLE001
                last_err = str(exc)
                if attempt < self.rate_limit_max_attempts:
                    time.sleep(random.uniform(4.0, 10.0))
                    continue
                fail_count, deferred = self._note_failure(video_id)
                self._bump_stat("fail")
                if deferred:
                    log.info(
                        "[YT %s/%s] ↷ %s fail_count=%s exceeds threshold=%s, defer to final batch",
                        idx,
                        total,
                        video_id,
                        fail_count,
                        self.defer_after_failures,
                    )
                log.warning("[YT %s/%s] ✗ %s %s", idx, total, video_id, exc)
                return False

        fail_count, deferred = self._note_failure(video_id)
        self._bump_stat("fail")
        if deferred:
            log.info(
                "[YT %s/%s] ↷ %s fail_count=%s exceeds threshold=%s, defer to final batch",
                idx,
                total,
                video_id,
                fail_count,
                self.defer_after_failures,
            )
        log.warning("[YT %s/%s] ✗ %s exhausted attempts, last_err=%s", idx, total, video_id, last_err[-260:])
        return False

    def _run_pass(self, video_ids: list[str], total: int, pass_label: str) -> list[str]:
        failed: list[str] = []
        if not video_ids:
            return failed
        if not self.include_deferred:
            selected: list[str] = []
            deferred_count = 0
            for video_id in video_ids:
                if self._is_deferred(video_id):
                    deferred_count += 1
                    self._bump_stat("skip")
                    continue
                selected.append(video_id)
            if deferred_count:
                log.info(
                    "[YouTube/%s] %s deferred_now=%s (failure threshold=%s), postpone to final phase",
                    self.category,
                    pass_label,
                    deferred_count,
                    self.defer_after_failures,
                )
            video_ids = selected
            if not video_ids:
                return failed
        last_stats = self._stats_snapshot()

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_map = {
                executor.submit(self.download_one, video_id, idx, total): video_id
                for idx, video_id in enumerate(video_ids, 1)
            }
            done_count = 0
            for future in as_completed(future_map):
                video_id = future_map[future]
                ok = False
                try:
                    ok = future.result()
                except Exception as exc:  # noqa: BLE001
                    log.warning("[YouTube/%s] unexpected worker error for %s: %s", self.category, video_id, exc)
                if not ok and not self._already_done(video_id) and not self._is_deferred(video_id):
                    failed.append(video_id)
                done_count += 1
                if done_count % self.BATCH_SIZE == 0 and done_count < len(video_ids):
                    log.info("[YouTube/%s] %s progress %s/%s", self.category, pass_label, done_count, len(video_ids))
                    current_stats = self._stats_snapshot()
                    if current_stats == last_stats:
                        log.info(
                            "[YouTube/%s] batch had no new success/fail/skip, skip pause to speed up",
                            self.category,
                        )
                    else:
                        batch_pause(done_count // self.BATCH_SIZE, pause_min=8.0, pause_max=18.0)
                    last_stats = current_stats
        return failed

    def run(self, video_ids: list[str]) -> None:
        total = len(video_ids)
        log.info(
            "[YouTube/%s] start total=%s workers=%s retry_failed_passes=%s",
            self.category,
            total,
            self.max_workers,
            self.retry_failed_passes,
        )
        failed = self._run_pass(video_ids, total, "pass0")
        for retry_idx in range(1, self.retry_failed_passes + 1):
            if not failed:
                break
            log.info("[YouTube/%s] retry pass %s start failed=%s", self.category, retry_idx, len(failed))
            batch_pause(retry_idx, pause_min=8.0, pause_max=18.0)
            failed = self._run_pass(failed, len(failed), f"retry{retry_idx}")
        if failed:
            log.warning("[YouTube/%s] remaining failed after retries=%s", self.category, len(failed))
        log.info(
            "[YouTube/%s] done success=%s skip=%s fail=%s",
            self.category,
            self.stats["success"],
            self.stats["skip"],
            self.stats["fail"],
        )


def load_platform_ids(platform: str, record_name: str) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    root = DATA_TRACKING_ROOT / platform
    if not root.exists():
        return result
    for category_dir in sorted(root.iterdir()):
        if not category_dir.is_dir():
            continue
        record_path = category_dir / record_name
        if not record_path.exists():
            continue
        ids = [line.strip() for line in record_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if ids:
            result[category_dir.name] = ids
    return result


def summarize_plan(label: str, items: dict[str, list[str]], category: str | None, max_per_category: int) -> None:
    for cat, ids in items.items():
        if category and category != cat:
            continue
        planned = ids[:max_per_category] if max_per_category else ids
        log.info("[%s/%s] planned=%s", label, cat, len(planned))


def iter_selected_categories(
    items: dict[str, list[str]],
    category: str | None,
    max_per_category: int,
) -> Iterable[tuple[str, list[str]]]:
    for cat, ids in items.items():
        if category and category != cat:
            continue
        yield cat, ids[:max_per_category] if max_per_category else ids


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-scrape videos from data_tracking records")
    parser.add_argument("--platform", choices=["bilibili", "youtube", "all"], default="all")
    parser.add_argument("--category", type=str, default=None)
    parser.add_argument("--max-per-category", type=int, default=0)
    parser.add_argument("--data-root", type=str, default=str(DATA_ROOT))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--bilibili-workers", type=int, default=3)
    parser.add_argument("--youtube-workers", type=int, default=2)
    parser.add_argument("--retry-failed-passes", type=int, default=2)
    parser.add_argument("--youtube-proxy", type=str, default=None)
    parser.add_argument("--youtube-socket-timeout", type=int, default=15)
    parser.add_argument("--youtube-job-timeout", type=int, default=300)
    parser.add_argument("--youtube-probe-timeout", type=float, default=4.0)
    parser.add_argument("--youtube-force-ipv4", action="store_true")
    parser.add_argument("--yt-dlp-bin", type=str, default=os.environ.get("YTDLP_BIN", "yt-dlp"))
    parser.add_argument("--youtube-extractor-args", type=str, default=os.environ.get("YOUTUBE_EXTRACTOR_ARGS"))
    parser.add_argument("--youtube-cookies", type=str, default=os.environ.get("YOUTUBE_COOKIES"))
    parser.add_argument(
        "--youtube-cookies-from-browser",
        type=str,
        default=os.environ.get("YOUTUBE_COOKIES_FROM_BROWSER"),
    )
    parser.add_argument("--youtube-js-runtimes", type=str, default=os.environ.get("YOUTUBE_JS_RUNTIMES", "node"))
    parser.add_argument("--youtube-limit-rate", type=str, default=os.environ.get("YOUTUBE_LIMIT_RATE", "4M"))
    parser.add_argument(
        "--youtube-throttled-rate",
        type=str,
        default=os.environ.get("YOUTUBE_THROTTLED_RATE", "100K"),
    )
    parser.add_argument(
        "--youtube-sleep-interval",
        type=str,
        default=os.environ.get("YOUTUBE_SLEEP_INTERVAL", "1"),
    )
    parser.add_argument(
        "--youtube-max-sleep-interval",
        type=str,
        default=os.environ.get("YOUTUBE_MAX_SLEEP_INTERVAL", "4"),
    )
    parser.add_argument(
        "--youtube-rate-limit-cooldown",
        type=int,
        default=int(os.environ.get("YOUTUBE_RATE_LIMIT_COOLDOWN", "900")),
    )
    parser.add_argument(
        "--youtube-rate-limit-max-attempts",
        type=int,
        default=int(os.environ.get("YOUTUBE_RATE_LIMIT_MAX_ATTEMPTS", "2")),
    )
    parser.add_argument(
        "--youtube-defer-after-failures",
        type=int,
        default=int(os.environ.get("YOUTUBE_DEFER_AFTER_FAILURES", "2")),
    )
    parser.add_argument(
        "--youtube-include-deferred",
        action="store_true",
        default=os.environ.get("YOUTUBE_INCLUDE_DEFERRED", "0").lower() in {"1", "true", "yes", "on"},
    )
    args = parser.parse_args()

    data_root = resolve_data_root(args.data_root)
    (data_root / "bilibili_videos").mkdir(parents=True, exist_ok=True)
    (data_root / "youtube_videos").mkdir(parents=True, exist_ok=True)
    (data_root / "videos").mkdir(parents=True, exist_ok=True)
    (data_root / "tracking").mkdir(parents=True, exist_ok=True)

    log.info("repo_root=%s", REPO_ROOT)
    log.info("data_root=%s", data_root)
    log.info(
        "platform=%s category=%s max_per_category=%s dry_run=%s bilibili_workers=%s youtube_workers=%s retry_failed_passes=%s youtube_proxy=%s youtube_socket_timeout=%s youtube_job_timeout=%s youtube_force_ipv4=%s yt_dlp_bin=%s youtube_extractor_args=%s youtube_cookies=%s youtube_cookies_from_browser=%s youtube_js_runtimes=%s youtube_limit_rate=%s youtube_throttled_rate=%s youtube_sleep_interval=%s youtube_max_sleep_interval=%s youtube_rate_limit_cooldown=%s youtube_rate_limit_max_attempts=%s youtube_defer_after_failures=%s youtube_include_deferred=%s",
        args.platform,
        args.category or "all",
        args.max_per_category or "all",
        args.dry_run,
        args.bilibili_workers,
        args.youtube_workers,
        args.retry_failed_passes,
        args.youtube_proxy or os.environ.get("YOUTUBE_PROXY") or os.environ.get("HTTPS_PROXY") or os.environ.get("ALL_PROXY") or "none",
        args.youtube_socket_timeout,
        args.youtube_job_timeout,
        args.youtube_force_ipv4,
        args.yt_dlp_bin,
        args.youtube_extractor_args or "none",
        args.youtube_cookies or "none",
        args.youtube_cookies_from_browser or "none",
        args.youtube_js_runtimes or "none",
        args.youtube_limit_rate,
        args.youtube_throttled_rate,
        args.youtube_sleep_interval,
        args.youtube_max_sleep_interval,
        args.youtube_rate_limit_cooldown,
        args.youtube_rate_limit_max_attempts,
        args.youtube_defer_after_failures,
        args.youtube_include_deferred,
    )

    bilibili_ids = load_platform_ids("bilibili", "downloaded_bvids.txt")
    youtube_ids = load_platform_ids("youtube", "downloaded_video_ids.txt")

    if args.platform in ("bilibili", "all"):
        summarize_plan("Bilibili", bilibili_ids, args.category, args.max_per_category)
        if not args.dry_run:
            for cat, ids in iter_selected_categories(bilibili_ids, args.category, args.max_per_category):
                BilibiliReScraper(
                    data_root,
                    cat,
                    max_workers=args.bilibili_workers,
                    retry_failed_passes=args.retry_failed_passes,
                ).run(ids)

    if args.platform in ("youtube", "all"):
        youtube_proxy = (
            args.youtube_proxy
            or os.environ.get("YOUTUBE_PROXY")
            or os.environ.get("HTTPS_PROXY")
            or os.environ.get("https_proxy")
            or os.environ.get("ALL_PROXY")
            or os.environ.get("all_proxy")
        )
        if not youtube_proxy:
            ok, detail = youtube_connectivity_probe(args.youtube_probe_timeout)
            if not ok:
                log.error("[YouTube] connectivity probe failed: %s", detail)
                log.error("[YouTube] please configure --youtube-proxy (or env YOUTUBE_PROXY/HTTPS_PROXY/ALL_PROXY)")
                if args.platform == "youtube":
                    return
                log.warning("[YouTube] skip youtube tasks due to unreachable network")
                youtube_ids = {}

        summarize_plan("YouTube", youtube_ids, args.category, args.max_per_category)
        if not args.dry_run:
            for cat, ids in iter_selected_categories(youtube_ids, args.category, args.max_per_category):
                YouTubeReScraper(
                    data_root,
                    cat,
                    max_workers=args.youtube_workers,
                    retry_failed_passes=args.retry_failed_passes,
                    proxy=youtube_proxy,
                    socket_timeout=args.youtube_socket_timeout,
                    job_timeout=args.youtube_job_timeout,
                    force_ipv4=args.youtube_force_ipv4,
                    yt_dlp_bin=args.yt_dlp_bin,
                    extractor_args=args.youtube_extractor_args,
                    cookies=args.youtube_cookies,
                    cookies_from_browser=args.youtube_cookies_from_browser,
                    js_runtimes=args.youtube_js_runtimes,
                    limit_rate=args.youtube_limit_rate,
                    throttled_rate=args.youtube_throttled_rate,
                    sleep_interval=args.youtube_sleep_interval,
                    max_sleep_interval=args.youtube_max_sleep_interval,
                    rate_limit_cooldown=args.youtube_rate_limit_cooldown,
                    rate_limit_max_attempts=args.youtube_rate_limit_max_attempts,
                    defer_after_failures=args.youtube_defer_after_failures,
                    include_deferred=args.youtube_include_deferred,
                ).run(ids)

    log.info("=== re-scrape complete ===")


if __name__ == "__main__":
    main()
