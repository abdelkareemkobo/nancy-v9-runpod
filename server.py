"""Production-hardened RunPod Load-Balancing Serverless worker for Nancy v9.

- Zero runtime pip installs: all deps are pinned and baked into the slim Docker image.
- Binds :8000 immediately; /ping returns 204 during weight fetch + CUDA warmup, 200 when ready, 503 when unhealthy.
- Enforces CUDA, auth token, pinned model revision, and complete model artifact verification by default.
- Duration-bucketed priority micro-batcher (max_batch=16, short <=8s vs long >8s): X-Priority: final beats preview.
- Explicit no_speech responses on silent/empty decodes, runaway repetition-loop guard, EOS truncation detection,
  bounded ingress streaming, preview trailing-25s capping, and clean worker poisoning on OOM/errors/watchdog.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import math
import os
import re
import signal
from collections import deque
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response

try:
    import torch
except ImportError:  # pragma: no cover - allows CPU-only unit tests without torch installed
    torch = None  # type: ignore[assignment]

try:
    from huggingface_hub import snapshot_download
except ImportError:  # pragma: no cover
    snapshot_download = None  # type: ignore[assignment]

try:
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
except ImportError:  # pragma: no cover
    AutoModelForSpeechSeq2Seq = None  # type: ignore[assignment]
    AutoProcessor = None  # type: ignore[assignment]


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


MODEL_DIR = Path(os.environ.get("NANCY_MODEL_DIR", "/tmp/nancy_v9"))
RUNPOD_CACHE_HUB = Path(os.environ.get("RUNPOD_HF_CACHE_HUB", "/runpod-volume/huggingface-cache/hub"))
HF_REPO = os.environ.get("NANCY_HF_REPO", "Abdelkareem/nancy-streaming-asr-nano").strip()
HF_REV = os.environ.get("NANCY_HF_REV", "main").strip()
TOKEN = os.environ.get("NANCY_STT_TOKEN", "").strip()
DEFAULT_LANG = os.environ.get("NANCY_DEFAULT_LANG", "ar").strip().lower()

REQUIRE_CUDA = _env_bool("NANCY_REQUIRE_CUDA", True)
REQUIRE_AUTH = _env_bool("NANCY_REQUIRE_AUTH", True)
REQUIRE_PINNED_REV = _env_bool("NANCY_REQUIRE_PINNED_REV", True)
EXIT_ON_UNHEALTHY = _env_bool("NANCY_EXIT_ON_UNHEALTHY", False)

MAX_BATCH = int(os.environ.get("NANCY_MAX_BATCH", "16"))
COALESCE_MS = float(os.environ.get("NANCY_COALESCE_MS", "8.0"))
WATCHDOG_S = float(os.environ.get("NANCY_WATCHDOG_S", "15.0"))
MAX_CONSECUTIVE_ERRORS = int(os.environ.get("NANCY_MAX_CONSECUTIVE_ERRORS", "3"))
MAX_NEW_TOKENS = int(os.environ.get("NANCY_MAX_NEW_TOKENS", "256"))
SHORT_DURATION_BUCKET_S = float(os.environ.get("NANCY_SHORT_BUCKET_S", "8.0"))

RATE = 16_000
MAX_BODY_BYTES = 120 * RATE * 2
MAX_CHUNK_SAMPLES = 25 * RATE
BODY_READ_TIMEOUT_S = 3.0

_FLOATING_REVS = frozenset({"main", "master", "head", "latest"})
_BCP47_AR_RE = re.compile(r"^ar-[a-z]{2,3}$")
_BCP47_EN_RE = re.compile(r"^en-[a-z]{2,3}$")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("nancy-v9-runpod")


class BootConfigError(RuntimeError):
    """Typed startup configuration/integrity error with a safe machine-readable code."""

    def __init__(self, code: str, detail: str):
        super().__init__(detail)
        self.code = code


@dataclass(frozen=True)
class DecodeOutput:
    text: str
    truncated: bool = False


def _default_shutdown_hook(reason: str) -> None:
    log.error("Triggering clean process shutdown (SIGTERM) due to unhealthy worker: %s", reason)
    os.kill(os.getpid(), signal.SIGTERM)


SHUTDOWN_HOOK: Callable[[str], None] = _default_shutdown_hook


def _schedule_unhealthy_shutdown(reason: str) -> None:
    if not EXIT_ON_UNHEALTHY:
        return
    try:
        loop = asyncio.get_running_loop()
        loop.call_later(0.05, SHUTDOWN_HOOK, reason)
    except RuntimeError:
        SHUTDOWN_HOOK(reason)


def _is_cuda_oom(exc: BaseException) -> bool:
    if torch is not None:
        cuda_mod = getattr(torch, "cuda", None)
        oom_cls = getattr(cuda_mod, "OutOfMemoryError", None) if cuda_mod is not None else None
        if isinstance(oom_cls, type) and isinstance(exc, oom_cls):
            return True
    if type(exc).__name__ == "OutOfMemoryError":
        return True
    msg = str(exc).lower()
    return isinstance(exc, RuntimeError) and "cuda" in msg and "out of memory" in msg


def _validate_auth_config() -> None:
    if REQUIRE_AUTH and not TOKEN:
        raise BootConfigError(
            "auth_token_missing",
            "NANCY_STT_TOKEN must be set when NANCY_REQUIRE_AUTH=1",
        )


def _validate_model_revision(rev: str | None = None, *, require_pinned: bool | None = None) -> str:
    raw = (HF_REV if rev is None else rev).strip()
    pinned = REQUIRE_PINNED_REV if require_pinned is None else require_pinned
    if not raw:
        raise BootConfigError("model_rev_missing", "NANCY_HF_REV must not be empty")
    if pinned and (raw.lower() in _FLOATING_REVS or raw.lower().startswith("refs/heads/")):
        raise BootConfigError(
            "model_rev_unpinned",
            f"Floating revision {raw!r} refused when NANCY_REQUIRE_PINNED_REV=1; "
            "pin a 40-hex commit SHA or explicit non-main revision",
        )
    if ".." in raw or "/" in raw or "\\" in raw:
        raise BootConfigError("model_rev_invalid", f"Unsafe model revision {raw!r}")
    return raw


def _nonempty_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _verify_model_artifacts(model_dir: Path) -> bool:
    """Verify a checkpoint directory has config, tokenizer/processor config, and weights."""
    if not model_dir.is_dir():
        return False
    if not _nonempty_file(model_dir / "config.json"):
        return False
    has_tok_or_proc = any(
        _nonempty_file(model_dir / fname)
        for fname in (
            "tokenizer_config.json",
            "tokenizer.json",
            "processor_config.json",
            "preprocessor_config.json",
        )
    )
    if not has_tok_or_proc:
        return False
    if _nonempty_file(model_dir / "model.safetensors"):
        return True
    index_file = model_dir / "model.safetensors.index.json"
    if _nonempty_file(index_file):
        try:
            data = json.loads(index_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        if not isinstance(data, dict):
            return False
        weight_map = data.get("weight_map")
        if not isinstance(weight_map, dict):
            return False
        shards = {v for v in weight_map.values() if isinstance(v, str) and v}
        if not shards:
            return False
        return all(
            "/" not in shard
            and "\\" not in shard
            and ".." not in shard
            and _nonempty_file(model_dir / shard)
            for shard in shards
        )
    return False


def _resolve_cached_model_dir(repo_id: str, rev: str | None = None) -> Path | None:
    """Resolve RunPod Serverless Cached Model path ONLY for the exact requested revision.

    Never falls back to an arbitrary snapshot when the requested revision is absent or incomplete.
    """
    if "/" not in repo_id:
        return None
    requested_rev = (HF_REV if rev is None else rev).strip()
    if not requested_rev or ".." in requested_rev or "/" in requested_rev or "\\" in requested_rev:
        return None
    org, name = repo_id.split("/", 1)
    model_root = RUNPOD_CACHE_HUB / f"models--{org}--{name}"
    snaps = model_root / "snapshots"
    if not model_root.is_dir() or not snaps.is_dir():
        return None

    direct = snaps / requested_rev
    if direct.is_dir():
        if _verify_model_artifacts(direct):
            return direct
        log.warning("Cached snapshot %s for revision %s is incomplete; ignoring", direct, requested_rev)
        return None

    ref_file = model_root / "refs" / requested_rev
    if ref_file.is_file():
        try:
            resolved_sha = ref_file.read_text(encoding="utf-8").strip()
        except OSError:
            return None
        if not resolved_sha or ".." in resolved_sha or "/" in resolved_sha or "\\" in resolved_sha:
            return None
        cand = snaps / resolved_sha
        if _verify_model_artifacts(cand):
            return cand
        log.warning(
            "Cached snapshot %s (from ref %s) is missing or incomplete; ignoring",
            cand,
            requested_rev,
        )
        return None

    return None


def _parse_language(raw_lang: str | None) -> str | None:
    """Validate and normalize query language: 'ar', 'en', or 'auto' (-> None)."""
    val = (raw_lang if raw_lang is not None and raw_lang.strip() else DEFAULT_LANG).strip().lower()
    if val == "auto":
        return None
    if val == "ar" or _BCP47_AR_RE.fullmatch(val):
        return "ar"
    if val == "en" or _BCP47_EN_RE.fullmatch(val):
        return "en"
    raise HTTPException(400, "Unsupported language (allowed: ar, en, auto)")


async def _read_bounded_body(
    request: Request,
    *,
    max_bytes: int = MAX_BODY_BYTES,
    timeout_s: float = BODY_READ_TIMEOUT_S,
) -> bytes:
    """Reject oversized requests via Content-Length and bounded streaming before buffering."""
    cl_header = request.headers.get("content-length")
    if cl_header is not None:
        try:
            content_length = int(cl_header)
        except ValueError:
            raise HTTPException(400, "Invalid Content-Length header") from None
        if content_length < 0:
            raise HTTPException(400, "Invalid Content-Length header")
        if content_length > max_bytes:
            raise HTTPException(413, "Payload too large")

    buf = bytearray()

    async def _consume() -> bytes:
        async for chunk in request.stream():
            if not chunk:
                continue
            if len(buf) + len(chunk) > max_bytes:
                raise HTTPException(413, "Payload too large")
            buf.extend(chunk)
        return bytes(buf)

    try:
        return await asyncio.wait_for(_consume(), timeout=timeout_s)
    except TimeoutError:
        raise HTTPException(408, "Request body read timeout") from None


def split_safe_chunks(wav: np.ndarray, max_samples: int = MAX_CHUNK_SAMPLES) -> list[np.ndarray]:
    n = len(wav)
    if n <= max_samples:
        return [wav]
    k = math.ceil(n / max_samples)
    win, step, search = int(0.04 * RATE), int(0.02 * RATE), int(2.0 * RATE)
    cuts = [0]
    for i in range(1, k):
        prev = cuts[-1]
        rem = k - i
        lo = max(prev + 4 * RATE, n - rem * max_samples)
        hi = min(prev + max_samples, n - rem * 4 * RATE)
        target = prev + (n - prev) // (rem + 1)
        s_lo, s_hi = max(lo, target - search), min(hi, target + search)
        best, best_e, best_d = max(lo, min(hi, target)), float("inf"), float("inf")
        for pos in range(s_lo, max(s_lo, s_hi - win + 1), step):
            seg = wav[pos : pos + win]
            e = float(np.dot(seg, seg))
            d = abs(pos - target)
            if e < best_e - 1e-12 or (abs(e - best_e) <= 1e-12 and d < best_d):
                best_e, best_d, best = e, d, pos + win // 2
        cuts.append(best)
    cuts.append(n)
    return [wav[cuts[i] : cuts[i + 1]] for i in range(len(cuts) - 1)]


def is_repetition_loop(text: str | None, *, min_repeats: int = 8, max_span: int = 8) -> bool:
    """Return True ONLY on genuine runaway repetition loops (>=8 consecutive repeats of a 1..8-word span).

    Empty or whitespace-only transcripts are NOT repetition loops (they represent no_speech).
    """
    if not isinstance(text, str) or not text.strip():
        return False
    words = text.split()
    n = len(words)
    for span in range(1, max_span + 1):
        if n < span * min_repeats:
            continue
        for offset in range(span):
            run = 1
            prev = words[offset : offset + span]
            for pos in range(offset + span, n - span + 1, span):
                cur = words[pos : pos + span]
                if cur == prev:
                    run += 1
                    if run >= min_repeats:
                        return True
                else:
                    prev = cur
                    run = 1
    return False


def _normalize_eos_ids(val: Any) -> set[int]:
    if val is None:
        return set()
    if isinstance(val, int):
        return {val}
    if isinstance(val, (list, tuple, set)):
        return {int(v) for v in val if v is not None}
    return set()


def _detect_truncated_sequences(
    gen_rows: list[list[int]],
    *,
    prompt_len: int,
    max_new_tokens: int,
    eos_token_ids: set[int],
    pad_token_id: int | None,
) -> list[bool]:
    """Detect sequences that hit max_new_tokens without emitting an EOS token."""
    flags: list[bool] = []
    for row in gen_rows:
        new_tokens = list(row[prompt_len:]) if prompt_len > 0 else list(row)
        if pad_token_id is not None and pad_token_id not in eos_token_ids:
            while new_tokens and new_tokens[-1] == pad_token_id:
                new_tokens.pop()
        has_eos = bool(eos_token_ids) and any(tok in eos_token_ids for tok in new_tokens)
        flags.append((not has_eos) and (len(new_tokens) >= max_new_tokens))
    return flags


def _normalize_decode_item(item: DecodeOutput | str | None) -> DecodeOutput:
    if isinstance(item, DecodeOutput):
        return item
    if isinstance(item, str):
        return DecodeOutput(text=item, truncated=False)
    return DecodeOutput(text="", truncated=False)


@dataclass
class _Row:
    wav: np.ndarray
    lang: str | None
    bucket: str
    fut: asyncio.Future[DecodeOutput | str | None]
    deadline: float
    is_preview: bool


class PriorityBatcher:
    def __init__(
        self,
        decoder: Callable[[list[np.ndarray], str | None], list[DecodeOutput | str | None]],
        *,
        max_batch: int | None = None,
        coalesce_ms: float | None = None,
        preview_shed_finals: int = 4,
        max_preview_queue: int = 24,
        max_final_queue: int = 32,
        watchdog_s: float | None = None,
        max_consecutive_errors: int | None = None,
        short_bucket_s: float | None = None,
        on_unhealthy: Callable[[str], None] | None = None,
    ):
        self.decoder = decoder
        self.max_batch = MAX_BATCH if max_batch is None else max_batch
        self.coalesce_s = (COALESCE_MS if coalesce_ms is None else coalesce_ms) / 1000.0
        self.preview_shed_finals = preview_shed_finals
        self.max_preview_queue = max_preview_queue
        self.max_final_queue = max_final_queue
        self.watchdog_s = WATCHDOG_S if watchdog_s is None else watchdog_s
        self.max_consecutive_errors = (
            MAX_CONSECUTIVE_ERRORS if max_consecutive_errors is None else max_consecutive_errors
        )
        short_s = SHORT_DURATION_BUCKET_S if short_bucket_s is None else short_bucket_s
        self.short_bucket_samples = int(short_s * RATE)
        self._on_unhealthy = on_unhealthy

        self.finals: deque[_Row] = deque()
        self.previews: deque[_Row] = deque()
        self.wake = asyncio.Event()
        self.unhealthy = False
        self.poison_reason = ""
        self.consecutive_errors = 0
        self._had_deferred = False
        self.stats = {
            "final_ok": 0,
            "preview_ok": 0,
            "preview_shed": 0,
            "batches": 0,
            "short_batches": 0,
            "long_batches": 0,
            "no_speech": 0,
            "truncated": 0,
            "repetition_loops": 0,
            "decode_errors": 0,
        }
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        self._reject_queued("Worker shutting down")

    def _bucket_for(self, wav: np.ndarray) -> str:
        return "short" if len(wav) <= self.short_bucket_samples else "long"

    def _reject_queued(self, detail: str = "Worker unhealthy") -> None:
        for q in (self.finals, self.previews):
            while q:
                row = q.popleft()
                if not row.fut.done():
                    row.fut.set_exception(HTTPException(503, detail))

    def _poison(self, reason: str, active_batch: list[_Row] | None = None) -> None:
        already_unhealthy = self.unhealthy
        self.unhealthy = True
        if not self.poison_reason:
            self.poison_reason = reason
        for row in active_batch or ():
            if not row.fut.done():
                row.fut.set_exception(HTTPException(503, "Worker unhealthy"))
        self._reject_queued("Worker unhealthy")
        self.wake.set()
        if not already_unhealthy and self._on_unhealthy is not None:
            self._on_unhealthy(reason)

    async def submit(
        self,
        chunks: list[np.ndarray],
        *,
        lang: str | None,
        is_preview: bool,
        budget_s: float,
    ) -> tuple[list[str], bool]:
        if self.unhealthy:
            raise HTTPException(503, "Worker unhealthy")
        if is_preview:
            if (
                len(self.finals) >= self.preview_shed_finals
                or len(self.previews) + len(chunks) > self.max_preview_queue
            ):
                self.stats["preview_shed"] += 1
                raise HTTPException(429, "Preview shed under load")
        elif len(self.finals) + len(chunks) > self.max_final_queue:
            raise HTTPException(429, "Final queue full")

        loop = asyncio.get_running_loop()
        deadline = monotonic() + budget_s
        rows = [
            _Row(c, lang, self._bucket_for(c), loop.create_future(), deadline, is_preview)
            for c in chunks
        ]
        (self.previews if is_preview else self.finals).extend(rows)
        self.wake.set()
        try:
            raw_outs = await asyncio.wait_for(asyncio.gather(*(r.fut for r in rows)), timeout=budget_s)
        except TimeoutError:
            for r in rows:
                if not r.fut.done():
                    r.fut.cancel()
            raise HTTPException(503, "Decode timeout") from None
        except asyncio.CancelledError:
            task = asyncio.current_task()
            for r in rows:
                if not r.fut.done():
                    r.fut.cancel()
            if task is not None and task.cancelling() > 0:
                raise
            # A queued row future was cancelled externally / on expiry — never leak CancelledError.
            raise HTTPException(503, "Decode timeout") from None

        outs = [_normalize_decode_item(item) for item in raw_outs]
        if any(is_repetition_loop(o.text) for o in outs):
            self.stats["repetition_loops"] += 1
            raise HTTPException(503, "Repetition loop detected")

        texts = [o.text.strip() for o in outs if o.text.strip()]
        truncated = any(o.truncated for o in outs)
        if truncated:
            self.stats["truncated"] += 1
        if not texts:
            self.stats["no_speech"] += 1
        self.stats["preview_ok" if is_preview else "final_ok"] += 1
        return texts, truncated

    def _pop_batch(self) -> list[_Row]:
        now = monotonic()
        batch: list[_Row] = []
        batch_key: tuple[str | None, str] | None = None
        any_deferred = False
        for q in (self.finals, self.previews):
            deferred: list[_Row] = []
            while q and len(batch) < self.max_batch:
                r = q.popleft()
                if r.fut.cancelled() or r.fut.done():
                    continue
                if r.deadline <= now:
                    r.fut.set_exception(HTTPException(503, "Decode timeout"))
                    continue
                row_key = (r.lang, r.bucket)
                if batch_key is None:
                    batch_key = row_key
                if row_key != batch_key:
                    deferred.append(r)
                    continue
                batch.append(r)
            if deferred:
                any_deferred = True
                for d in reversed(deferred):
                    q.appendleft(d)
        self._had_deferred = any_deferred
        return batch

    async def _loop(self) -> None:
        while not self.unhealthy:
            while not self.finals and not self.previews:
                if self.unhealthy:
                    return
                self.wake.clear()
                await self.wake.wait()
            if self.unhealthy:
                self._reject_queued("Worker unhealthy")
                return
            if not self._had_deferred and (len(self.finals) + len(self.previews) < self.max_batch):
                await asyncio.sleep(self.coalesce_s)
            if self.unhealthy:
                self._reject_queued("Worker unhealthy")
                return
            batch = self._pop_batch()
            if not batch:
                continue
            self.stats["batches"] += 1
            if batch[0].bucket == "short":
                self.stats["short_batches"] += 1
            else:
                self.stats["long_batches"] += 1
            lang = batch[0].lang
            try:
                outs = await asyncio.wait_for(
                    asyncio.to_thread(self.decoder, [r.wav for r in batch], lang),
                    timeout=self.watchdog_s,
                )
                if len(outs) != len(batch):
                    raise RuntimeError(
                        f"Decoder output length mismatch: got {len(outs)}, expected {len(batch)}"
                    )
                self.consecutive_errors = 0
                for r, item in zip(batch, outs):
                    if not r.fut.done():
                        r.fut.set_result(item)
            except TimeoutError:
                self.stats["decode_errors"] += 1
                log.error("GPU watchdog timeout after %.1fs; poisoning worker", self.watchdog_s)
                self._poison("watchdog_timeout", batch)
                return
            except Exception as exc:
                self.stats["decode_errors"] += 1
                if _is_cuda_oom(exc):
                    log.exception("CUDA OOM during decode; poisoning worker")
                    self._poison("cuda_oom", batch)
                    return
                self.consecutive_errors += 1
                log.exception(
                    "Decoder error (%d/%d)",
                    self.consecutive_errors,
                    self.max_consecutive_errors,
                )
                for r in batch:
                    if not r.fut.done():
                        r.fut.set_exception(HTTPException(503, "Decode failed"))
                if self.consecutive_errors >= self.max_consecutive_errors:
                    log.error(
                        "Reached %d consecutive decoder errors; poisoning worker",
                        self.consecutive_errors,
                    )
                    self._poison("consecutive_decode_errors", [])
                    return


STATE: dict[str, Any] = {
    "ready": False,
    "error_code": "",
    "phase": "starting",
    "batcher": None,
    "gpu": "",
    "model_repo": HF_REPO,
    "model_rev": "",
}


def _resolve_model_path(rev: str) -> tuple[Path, str]:
    """Locate verified local or cached model artifacts, downloading if absent/incomplete."""
    t0 = monotonic()
    cached = _resolve_cached_model_dir(HF_REPO, rev=rev)
    if cached is not None:
        log.info("Using RunPod Cached Model from NVMe: %s (0ms download!)", cached)
        return cached, cached.name

    model_path = MODEL_DIR
    rev_marker = model_path / ".nancy_revision"
    marker_matches = (not rev_marker.is_file()) or (rev_marker.read_text(encoding="utf-8").strip() == rev)
    if not (_verify_model_artifacts(model_path) and marker_matches):
        if snapshot_download is None:
            raise BootConfigError("hf_hub_unavailable", "huggingface_hub is not installed")
        STATE["phase"] = "downloading_v9"
        log.info("Downloading %s@%s -> %s (hf-xet enabled)", HF_REPO, rev, model_path)
        snapshot_download(
            repo_id=HF_REPO,
            revision=rev,
            local_dir=str(model_path),
            token=os.environ.get("HF_TOKEN"),
            ignore_patterns=["*.md", "int8/*"],
        )
        if not _verify_model_artifacts(model_path):
            raise BootConfigError(
                "model_artifacts_incomplete",
                f"Downloaded model directory {model_path} is missing required artifacts",
            )
        try:
            rev_marker.write_text(rev, encoding="utf-8")
        except OSError:
            pass
        log.info("Downloaded v9 in %.1fs", monotonic() - t0)
    return model_path, rev


def _warmup_decoder(
    decoder: Callable[[list[np.ndarray], str | None], list[DecodeOutput | str | None]],
    lang: str | None,
) -> None:
    """Warm up both short (1s) and boundary-short/medium (8s) GPU shapes before readiness."""
    decoder([np.zeros(RATE, dtype=np.float32)], lang)
    decoder([np.zeros(8 * RATE, dtype=np.float32)], lang)


def _load_v9():
    t0 = monotonic()
    _validate_auth_config()
    requested_rev = _validate_model_revision()

    if torch is None:
        raise BootConfigError("torch_unavailable", "PyTorch is not installed")
    cuda_available = bool(torch.cuda.is_available())
    if REQUIRE_CUDA and not cuda_available:
        raise BootConfigError(
            "cuda_unavailable",
            "CUDA device required (NANCY_REQUIRE_CUDA=1) but torch.cuda.is_available() is False",
        )

    if AutoModelForSpeechSeq2Seq is None or AutoProcessor is None:
        raise BootConfigError("transformers_unavailable", "transformers is not installed")

    model_path, resolved_rev = _resolve_model_path(requested_rev)
    STATE["model_repo"] = HF_REPO
    STATE["model_rev"] = resolved_rev

    STATE["phase"] = "loading_cuda"
    torch.set_num_threads(4)
    device = "cuda" if cuda_available else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    proc = AutoProcessor.from_pretrained(str(model_path), local_files_only=True)
    model = (
        AutoModelForSpeechSeq2Seq.from_pretrained(str(model_path), dtype=dtype, local_files_only=True)
        .to(device)
        .eval()
    )

    gen_cfg = getattr(model, "generation_config", None)
    model_cfg = getattr(model, "config", None)
    tokenizer = getattr(proc, "tokenizer", None)
    eos_ids = (
        _normalize_eos_ids(getattr(gen_cfg, "eos_token_id", None))
        or _normalize_eos_ids(getattr(model_cfg, "eos_token_id", None))
        or _normalize_eos_ids(getattr(tokenizer, "eos_token_id", None))
    )
    pad_id = (
        getattr(gen_cfg, "pad_token_id", None)
        if getattr(gen_cfg, "pad_token_id", None) is not None
        else (
            getattr(model_cfg, "pad_token_id", None)
            if getattr(model_cfg, "pad_token_id", None) is not None
            else getattr(tokenizer, "pad_token_id", None)
        )
    )

    @torch.inference_mode()
    def _decode(wavs: list[np.ndarray], lang: str | None = None) -> list[DecodeOutput]:
        req_kwargs: dict[str, Any] = {
            "audio": wavs,
            "sampling_rate": RATE,
            "punctuation": True,
            "return_tensors": "pt",
        }
        if lang is not None:
            req_kwargs["language"] = lang
        inputs = proc.apply_transcription_request(**req_kwargs)
        cidx = inputs.pop("audio_chunk_index", None)
        dev_in = {
            k: (v.to(device, dtype=dtype) if v.is_floating_point() else v.to(device))
            for k, v in inputs.items()
            if isinstance(v, torch.Tensor)
        }
        gen = model.generate(**dev_in, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, use_cache=True)

        prompt_len = 0
        if "decoder_input_ids" in dev_in and hasattr(dev_in["decoder_input_ids"], "shape"):
            prompt_len = int(dev_in["decoder_input_ids"].shape[-1])
        elif "input_ids" in dev_in and hasattr(dev_in["input_ids"], "shape"):
            prompt_len = int(dev_in["input_ids"].shape[-1])
        elif getattr(model_cfg, "decoder_start_token_id", None) is not None:
            prompt_len = 1

        gen_rows = gen.detach().cpu().tolist() if hasattr(gen, "detach") else [list(r) for r in gen]
        seq_truncated = _detect_truncated_sequences(
            gen_rows,
            prompt_len=prompt_len,
            max_new_tokens=MAX_NEW_TOKENS,
            eos_token_ids=eos_ids,
            pad_token_id=pad_id,
        )

        if cidx is not None:
            dec_kwargs: dict[str, Any] = {"skip_special_tokens": True, "audio_chunk_index": cidx}
            if lang is not None:
                dec_kwargs["language"] = lang
            out = proc.decode(gen, **dec_kwargs)
        else:
            out = proc.batch_decode(gen, skip_special_tokens=True)
        texts = [out] if isinstance(out, str) else list(out)

        if cidx is not None:
            cidx_list = cidx.detach().cpu().tolist() if hasattr(cidx, "detach") else list(cidx)
            wav_truncated = [False] * len(texts)
            for chunk_i, wav_i in enumerate(cidx_list):
                raw_idx = wav_i[0] if isinstance(wav_i, (tuple, list)) and wav_i else wav_i
                idx_int = int(raw_idx)
                if 0 <= idx_int < len(wav_truncated) and chunk_i < len(seq_truncated) and seq_truncated[chunk_i]:
                    wav_truncated[idx_int] = True
        else:
            wav_truncated = [
                seq_truncated[i] if i < len(seq_truncated) else False for i in range(len(texts))
            ]

        results: list[DecodeOutput] = []
        for txt, trunc in zip(texts, wav_truncated):
            if trunc:
                log.warning(
                    "Decode hit max_new_tokens=%d without EOS (truncated output, len=%d chars)",
                    MAX_NEW_TOKENS,
                    len(txt),
                )
            results.append(DecodeOutput(text=txt, truncated=trunc))
        return results

    STATE["phase"] = "warming_gpu"
    _warmup_decoder(_decode, _parse_language(DEFAULT_LANG))
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    STATE["gpu"] = gpu_name
    log.info("Nancy v9 (%s@%s) warm and ready in %.1fs on %s", HF_REPO, resolved_rev, monotonic() - t0, gpu_name)
    return _decode


@asynccontextmanager
async def lifespan(_app: FastAPI):
    STATE.update(
        {
            "ready": False,
            "error_code": "",
            "phase": "starting",
            "batcher": None,
            "gpu": "",
            "model_repo": HF_REPO,
            "model_rev": "",
        }
    )

    async def _boot():
        try:
            _validate_auth_config()
            dec = await asyncio.to_thread(_load_v9)
            b = PriorityBatcher(dec, on_unhealthy=_schedule_unhealthy_shutdown)
            b.start()
            STATE["batcher"] = b
            STATE["phase"] = "ready"
            STATE["ready"] = True
        except BootConfigError as exc:
            STATE["phase"] = "failed"
            STATE["error_code"] = exc.code
            log.error("Boot configuration error [%s]: %s", exc.code, exc)
            _schedule_unhealthy_shutdown(exc.code)
        except Exception:
            STATE["phase"] = "failed"
            STATE["error_code"] = "boot_failed"
            log.exception("Boot failed")
            _schedule_unhealthy_shutdown("boot_failed")

    task = asyncio.create_task(_boot())
    try:
        yield
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        if STATE["batcher"] is not None:
            await STATE["batcher"].stop()
            STATE["batcher"] = None


app = FastAPI(lifespan=lifespan)


def _unhealthy() -> bool:
    b = STATE["batcher"]
    return bool(STATE["error_code"]) or (b is not None and b.unhealthy)


def _effective_error_code() -> str:
    if STATE["error_code"]:
        return str(STATE["error_code"])
    b = STATE["batcher"]
    if b is not None and b.unhealthy:
        return b.poison_reason or "worker_unhealthy"
    return ""


def _effective_phase() -> str:
    if _unhealthy() and STATE["phase"] == "ready":
        return "unhealthy"
    return str(STATE["phase"])


@app.get("/ping")
async def ping():
    if _unhealthy():
        return JSONResponse(
            {"status": "unhealthy", "phase": _effective_phase(), "error_code": _effective_error_code()},
            status_code=503,
        )
    if not STATE["ready"]:
        return Response(status_code=204)
    return {
        "status": "ready",
        "model": "nancy-v9",
        "model_repo": STATE["model_repo"],
        "model_rev": STATE["model_rev"],
        "gpu": STATE["gpu"],
    }


@app.get("/health")
async def health():
    unhealthy = _unhealthy()
    return JSONResponse(
        {
            "ready": bool(STATE["ready"] and not unhealthy),
            "phase": _effective_phase(),
            "gpu": STATE["gpu"],
            "model_repo": STATE["model_repo"],
            "model_rev": STATE["model_rev"],
            "error_code": _effective_error_code() if unhealthy else "",
        },
        status_code=503 if unhealthy else 200,
    )


@app.get("/ready")
async def ready():
    unhealthy = _unhealthy()
    if unhealthy or not STATE["ready"]:
        return JSONResponse(
            {
                "ready": False,
                "phase": _effective_phase(),
                "error_code": _effective_error_code() if unhealthy else "",
            },
            status_code=503,
        )
    return {
        "ready": True,
        "model": "nancy-v9",
        "model_repo": STATE["model_repo"],
        "model_rev": STATE["model_rev"],
        "gpu": STATE["gpu"],
        "stats": STATE["batcher"].stats,
    }


@app.post("/v1/transcribe")
async def transcribe(request: Request):
    if REQUIRE_AUTH:
        if not TOKEN:
            raise HTTPException(503, "Authentication misconfigured")
        provided = request.headers.get("X-Nancy-Token", "")
        if not provided or not hmac.compare_digest(provided, TOKEN):
            raise HTTPException(401, "Invalid token")
    elif TOKEN:
        provided = request.headers.get("X-Nancy-Token", "")
        if not provided or not hmac.compare_digest(provided, TOKEN):
            raise HTTPException(401, "Invalid token")

    if _unhealthy() or not STATE["ready"]:
        raise HTTPException(503, f"Not ready (phase={_effective_phase()})")

    lang = _parse_language(request.query_params.get("language"))
    is_preview = request.headers.get("X-Priority", "final").strip().lower() == "preview"
    priority = "preview" if is_preview else "final"

    raw = await _read_bounded_body(request, max_bytes=MAX_BODY_BYTES, timeout_s=BODY_READ_TIMEOUT_S)
    if not raw or len(raw) % 2 != 0:
        raise HTTPException(400, "Invalid PCM16 body")

    wav = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if is_preview and len(wav) > MAX_CHUNK_SAMPLES:
        wav = wav[-MAX_CHUNK_SAMPLES:]

    if not np.any(wav):
        return {"text": "", "no_speech": True, "truncated": False, "priority": priority}

    chunks = [wav] if is_preview else split_safe_chunks(wav)
    budget = 1.2 if is_preview else max(2.5, 1.5 * len(chunks))
    texts, truncated = await STATE["batcher"].submit(
        chunks, lang=lang, is_preview=is_preview, budget_s=budget
    )
    joined = " ".join(texts).strip()
    return {
        "text": joined,
        "no_speech": not bool(joined),
        "truncated": truncated,
        "priority": priority,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")), access_log=False)
