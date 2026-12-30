"""Minimal slim audio-only RunPod Load-Balancing Serverless worker for Nancy v9.

- Zero runtime pip installs: all deps are baked into the slim Docker image.
- Binds :8000 immediately; /ping returns 204 during weight fetch + CUDA warmup, 200 when ready.
- Priority micro-batcher (max_batch=8, 8ms coalesce): X-Priority: final ALWAYS beats preview.
- Safe <=25s energy-valley splitting + repetition guard + 15s stuck-GPU watchdog.
"""

from __future__ import annotations

import asyncio
import hmac
import logging
import math
import os
import traceback
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from huggingface_hub import snapshot_download
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

MODEL_DIR = Path(os.environ.get("NANCY_MODEL_DIR", "/tmp/nancy_v9"))
RUNPOD_CACHE_HUB = Path(os.environ.get("RUNPOD_HF_CACHE_HUB", "/runpod-volume/huggingface-cache/hub"))
HF_REPO = os.environ.get("NANCY_HF_REPO", "Abdelkareem/nancy-streaming-asr-nano")
HF_REV = os.environ.get("NANCY_HF_REV", "main")
TOKEN = os.environ.get("NANCY_STT_TOKEN", "").strip()
DEFAULT_LANG = os.environ.get("NANCY_DEFAULT_LANG", "ar")


def _resolve_cached_model_dir(repo_id: str) -> Path | None:
    """Resolve RunPod Serverless Cached Model path if mounted on the host NVMe."""
    if "/" not in repo_id:
        return None
    org, name = repo_id.split("/", 1)
    model_root = RUNPOD_CACHE_HUB / f"models--{org}--{name}"
    if not model_root.is_dir():
        return None
    refs_main = model_root / "refs" / HF_REV
    snaps = model_root / "snapshots"
    if refs_main.is_file():
        snap = snaps / refs_main.read_text().strip()
        if (snap / "config.json").is_file():
            return snap
    if snaps.is_dir():
        for cand in sorted(snaps.iterdir(), reverse=True):
            if (cand / "config.json").is_file():
                return cand
    return None

RATE = 16_000
MAX_BODY_BYTES = 120 * RATE * 2
MAX_CHUNK_SAMPLES = 25 * RATE

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("nancy-v9-runpod")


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


def is_degenerate(text: str | None) -> bool:
    if not isinstance(text, str) or not text.strip():
        return True
    words = text.split()
    for span in range(1, 9):
        if len(words) >= span * 6:
            tail = words[-span:]
            if all(words[-span * (k + 1) : (-span * k if k else None)] == tail for k in range(6)):
                return True
    return False


@dataclass
class _Row:
    wav: np.ndarray
    lang: str
    fut: asyncio.Future[str | None]
    deadline: float
    is_preview: bool


class PriorityBatcher:
    def __init__(self, decoder, *, max_batch=8, coalesce_ms=8.0, preview_shed_finals=4, watchdog_s=15.0):
        self.decoder = decoder
        self.max_batch = max_batch
        self.coalesce_s = coalesce_ms / 1000.0
        self.preview_shed_finals = preview_shed_finals
        self.watchdog_s = watchdog_s
        self.finals: deque[_Row] = deque()
        self.previews: deque[_Row] = deque()
        self.wake = asyncio.Event()
        self.unhealthy = False
        self.stats = {"final_ok": 0, "preview_ok": 0, "preview_shed": 0, "batches": 0}
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)

    async def submit(self, chunks: list[np.ndarray], *, lang: str, is_preview: bool, budget_s: float) -> list[str]:
        if self.unhealthy:
            raise HTTPException(503, "Worker unhealthy")
        if is_preview:
            if len(self.finals) >= self.preview_shed_finals or len(self.previews) + len(chunks) > 24:
                self.stats["preview_shed"] += 1
                raise HTTPException(429, "Preview shed under load")
        elif len(self.finals) + len(chunks) > 96:
            raise HTTPException(429, "Final queue full")

        loop = asyncio.get_running_loop()
        deadline = monotonic() + budget_s
        rows = [_Row(c, lang, loop.create_future(), deadline, is_preview) for c in chunks]
        (self.previews if is_preview else self.finals).extend(rows)
        self.wake.set()
        try:
            outs = await asyncio.wait_for(asyncio.gather(*(r.fut for r in rows)), timeout=budget_s)
        except TimeoutError:
            for r in rows:
                if not r.fut.done():
                    r.fut.cancel()
            raise HTTPException(503, "Decode timeout") from None
        if any(is_degenerate(t) for t in outs):
            raise HTTPException(503, "Degenerate decode output")
        self.stats["preview_ok" if is_preview else "final_ok"] += 1
        return [t.strip() for t in outs if t]

    def _pop_batch(self) -> list[_Row]:
        now = monotonic()
        batch: list[_Row] = []
        batch_lang: str | None = None
        for q in (self.finals, self.previews):
            deferred: list[_Row] = []
            while q and len(batch) < self.max_batch:
                r = q.popleft()
                if r.fut.cancelled() or r.deadline <= now:
                    if not r.fut.done():
                        r.fut.cancel()
                    continue
                if batch_lang is None:
                    batch_lang = r.lang
                if r.lang != batch_lang:
                    deferred.append(r)
                    continue
                batch.append(r)
            for d in reversed(deferred):
                q.appendleft(d)
        return batch

    async def _loop(self) -> None:
        while True:
            while not self.finals and not self.previews:
                self.wake.clear()
                await self.wake.wait()
            if len(self.finals) + len(self.previews) < self.max_batch:
                await asyncio.sleep(self.coalesce_s)
            batch = self._pop_batch()
            if not batch:
                continue
            self.stats["batches"] += 1
            lang = batch[0].lang
            try:
                outs = await asyncio.wait_for(
                    asyncio.to_thread(self.decoder, [r.wav for r in batch], lang),
                    timeout=self.watchdog_s,
                )
                for r, txt in zip(batch, outs):
                    if not r.fut.done():
                        r.fut.set_result(txt)
            except TimeoutError:
                self.unhealthy = True
                for r in batch:
                    if not r.fut.done():
                        r.fut.set_exception(HTTPException(503, "Watchdog"))
            except Exception as exc:  # noqa: BLE001
                for r in batch:
                    if not r.fut.done():
                        r.fut.set_exception(HTTPException(503, str(exc)))


STATE: dict = {"ready": False, "error": "", "phase": "starting", "batcher": None, "gpu": ""}


def _load_v9():
    t0 = monotonic()
    cached = _resolve_cached_model_dir(HF_REPO)
    if cached is not None:
        model_path = cached
        log.info("Using RunPod Cached Model from NVMe: %s (0ms download!)", model_path)
    else:
        model_path = MODEL_DIR
        if not (model_path / "config.json").is_file():
            STATE["phase"] = "downloading_v9"
            log.info("Downloading %s@%s -> %s (hf-xet enabled)", HF_REPO, HF_REV, model_path)
            snapshot_download(
                repo_id=HF_REPO,
                revision=HF_REV,
                local_dir=str(model_path),
                token=os.environ.get("HF_TOKEN"),
                ignore_patterns=["*.md", "int8/*"],
            )
            log.info("Downloaded v9 in %.1fs", monotonic() - t0)

    STATE["phase"] = "loading_cuda"
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    proc = AutoProcessor.from_pretrained(str(model_path), local_files_only=True)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(str(model_path), dtype=dtype, local_files_only=True).to(device).eval()

    @torch.inference_mode()
    def _decode(wavs: list[np.ndarray], lang: str = DEFAULT_LANG) -> list[str]:
        inputs = proc.apply_transcription_request(
            audio=wavs, sampling_rate=RATE, language=lang, punctuation=True, return_tensors="pt"
        )
        cidx = inputs.pop("audio_chunk_index", None)
        dev_in = {
            k: (v.to(device, dtype=dtype) if v.is_floating_point() else v.to(device))
            for k, v in inputs.items()
            if isinstance(v, torch.Tensor)
        }
        gen = model.generate(**dev_in, max_new_tokens=256, do_sample=False, use_cache=True)
        out = (
            proc.decode(gen, skip_special_tokens=True, audio_chunk_index=cidx, language=lang)
            if cidx is not None
            else proc.batch_decode(gen, skip_special_tokens=True)
        )
        return [out] if isinstance(out, str) else list(out)

    STATE["phase"] = "warming_gpu"
    _decode([np.zeros(RATE, dtype=np.float32)], DEFAULT_LANG)
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    STATE["gpu"] = gpu_name
    log.info("Nancy v9 warm and ready in %.1fs on %s", monotonic() - t0, gpu_name)
    return _decode


@asynccontextmanager
async def lifespan(_app: FastAPI):
    async def _boot():
        try:
            dec = await asyncio.to_thread(_load_v9)
            b = PriorityBatcher(dec)
            b.start()
            STATE["batcher"] = b
            STATE["phase"] = "ready"
            STATE["ready"] = True
        except Exception:  # noqa: BLE001
            STATE["error"] = traceback.format_exc()[-1500:]
            log.exception("Boot failed")

    task = asyncio.create_task(_boot())
    try:
        yield
    finally:
        task.cancel()
        if STATE["batcher"]:
            await STATE["batcher"].stop()


app = FastAPI(lifespan=lifespan)


def _unhealthy() -> bool:
    b = STATE["batcher"]
    return bool(STATE["error"]) or (b is not None and b.unhealthy)


@app.get("/ping")
async def ping():
    if _unhealthy():
        return Response(status_code=503, content=STATE["error"] or "unhealthy")
    if not STATE["ready"]:
        return Response(status_code=204)
    return {"status": "ready", "model": "nancy-v9", "gpu": STATE["gpu"]}


@app.get("/health")
async def health():
    return JSONResponse(
        {"ready": STATE["ready"], "phase": STATE["phase"], "gpu": STATE["gpu"], "error": STATE["error"]},
        status_code=503 if _unhealthy() else 200,
    )


@app.get("/ready")
async def ready():
    if _unhealthy() or not STATE["ready"]:
        return JSONResponse({"ready": False, "phase": STATE["phase"], "error": STATE["error"]}, status_code=503)
    return {"ready": True, "model": "nancy-v9", "gpu": STATE["gpu"], "stats": STATE["batcher"].stats}


@app.post("/v1/transcribe")
async def transcribe(request: Request):
    if TOKEN:
        provided = request.headers.get("X-Nancy-Token", "")
        if not hmac.compare_digest(provided, TOKEN):
            raise HTTPException(401, "Invalid token")
    if _unhealthy() or not STATE["ready"]:
        raise HTTPException(503, f"Not ready (phase={STATE['phase']})")
    raw = await asyncio.wait_for(request.body(), timeout=3.0)
    if not raw or len(raw) % 2 != 0 or len(raw) > MAX_BODY_BYTES:
        raise HTTPException(400, "Invalid PCM16 body")
    wav = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if not np.any(wav):
        return {"text": "", "priority": "final"}
    lang = (request.query_params.get("language") or DEFAULT_LANG).split("-")[0].lower() or DEFAULT_LANG
    is_preview = request.headers.get("X-Priority", "final").lower() == "preview"
    chunks = [wav] if is_preview else split_safe_chunks(wav)
    budget = 0.85 if is_preview else 1.40
    texts = await STATE["batcher"].submit(chunks, lang=lang, is_preview=is_preview, budget_s=budget)
    return {"text": " ".join(texts).strip(), "priority": "preview" if is_preview else "final"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")), access_log=False)
