# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Minimal OpenAI-chat-compatible server for Florence-2, backed by Transformers.

Florence-2 has no native vLLM/OVMS support (custom encoder-decoder architecture,
task-prompt driven I/O rather than free-form chat), so this wraps the HF
reference implementation in just enough of the /v1/chat/completions contract
for LiteLLM's openai/ provider to route to it.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import hashlib
import io
import multiprocessing
import os
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator, Awaitable, Callable
from concurrent.futures.process import BrokenProcessPool
from typing import Any

import torch
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from images import ImageRejected, check_pixels, decode_data_url
from metrics import CONTENT_TYPE, Metrics
from PIL import Image, UnidentifiedImageError
from pool import announce_loaded, memory_available, memory_workers, parse_cpulist, wait_until_loaded, worker_cpus
from pydantic import BaseModel
from transformers import AutoProcessor, Florence2ForConditionalGeneration

# The checkpoint converted for transformers' built-in Florence-2 class; the microsoft/ one needs
# trust_remote_code, whose bundled code does not load on transformers 5.
MODEL_ID = os.environ.get("MODEL_ID", "florence-community/Florence-2-base")
# Florence-2 is prompted with a task tag (e.g. "<CAPTION>"); anything else
# falls back to this task since the model has no open-ended chat mode.
DEFAULT_TASK = os.environ.get("DEFAULT_TASK", "<MORE_DETAILED_CAPTION>")
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "1024"))

METRICS = Metrics(MODEL_ID, handlers={"/v1/chat/completions"})
# Intel Media AI Framework: worker processes, each with its own model on its own slice of the CPUs (pool.py).
# Generations running at once in one process contend for the same threads and multiply the memory: 32 captions
# in flight went over the memory limit. This process only routes requests to them.
WORKER: dict[str, Any] = {}  # in a worker process: its "processor" and "model"
POOL: dict[str, concurrent.futures.ProcessPoolExecutor] = {}  # in the server: the workers


LOAD_TIMEOUT = 1800  # seconds for every worker to load its model, the first start downloading it


def _load(slices: Any, pin: bool, barrier: Any) -> None:
    """A worker's initializer: its CPUs (pinned to them when FLORENCE_CPUS gave them), then its model."""
    cpus = slices.get()
    if pin:
        os.sched_setaffinity(0, cpus)
    torch.set_num_threads(len(cpus))
    WORKER["processor"] = AutoProcessor.from_pretrained(MODEL_ID)
    WORKER["model"] = Florence2ForConditionalGeneration.from_pretrained(MODEL_ID, dtype=torch.float32).eval()
    announce_loaded(barrier)


def _memory_limit() -> str | None:
    try:
        with open("/sys/fs/cgroup/memory.max", encoding="ascii") as limit:
            return limit.read()
    except OSError:
        return None


def _memory_info() -> str | None:
    try:
        with open("/proc/meminfo", encoding="ascii") as info:
            return info.read()
    except OSError:
        return None


def _start_pool() -> concurrent.futures.ProcessPoolExecutor:
    """Start every worker and load its model before the server answers /health."""
    # FLORENCE_CPUS: the VLM's CPUs from installation.sh (Docker's cpuset is not available everywhere, e.g. rootless).
    given = parse_cpulist(os.environ.get("FLORENCE_CPUS", ""))
    cpu_slices = worker_cpus(
        given or os.sched_getaffinity(0), memory_workers(_memory_limit(), memory_available(_memory_info()))
    )
    spawn = multiprocessing.get_context("spawn")
    slices, barrier = spawn.Queue(), spawn.Barrier(len(cpu_slices))
    for cpus in cpu_slices:
        slices.put(cpus)
    pool = concurrent.futures.ProcessPoolExecutor(
        len(cpu_slices), mp_context=spawn, initializer=_load, initargs=(slices, bool(given), barrier)
    )
    wait_until_loaded(pool, len(cpu_slices), LOAD_TIMEOUT)
    return pool


@contextlib.asynccontextmanager
async def _lifespan(_: FastAPI) -> AsyncIterator[None]:
    # Started once this module is imported: started during the import, the pool would deadlock on it, as sending
    # work to a worker imports this module by name. Workers import it too, and never start one.
    POOL["pool"] = _start_pool()
    yield
    POOL.pop("pool").shutdown(cancel_futures=True)


app = FastAPI(lifespan=_lifespan)


class ChatMessage(BaseModel):
    role: str
    content: Any


class ChatCompletionRequest(BaseModel):
    model: str = MODEL_ID
    messages: list[ChatMessage]


def _load_image(url: object) -> Image.Image:
    """The RGB image of a data: URL; remote URLs are refused, never fetched (see images.py)."""
    raw = decode_data_url(url)
    try:
        image = Image.open(io.BytesIO(raw))
        check_pixels(image.size)  # from the header, before the pixels are decoded
        return image.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ImageRejected("image_url data is not a readable image") from exc


NO_IMAGE_REPLY = "Florence-2 needs an image: send an image_url content part."


def _extract_image_and_task(messages: list[ChatMessage]) -> tuple[Image.Image | None, str]:
    image: Image.Image | None = None
    task = DEFAULT_TASK
    for message in messages:
        if message.role != "user":
            continue
        content = message.content
        parts = content if isinstance(content, list) else [{"type": "text", "text": content}]
        for part in parts:
            part_type = part.get("type")
            if part_type == "image_url":
                image_url = part.get("image_url")
                image = _load_image(image_url.get("url") if isinstance(image_url, dict) else image_url)
            elif part_type == "text":
                text = part.get("text", "").strip()
                if text.startswith("<") and ">" in text:
                    task = text

    return image, task


@app.exception_handler(ImageRejected)
async def image_rejected(_request: Request, exc: ImageRejected) -> JSONResponse:
    """400 in OpenAI's error shape, so LiteLLM passes the reason on instead of retrying a server error."""
    return JSONResponse({"error": {"message": str(exc), "type": "invalid_request_error"}}, status_code=400)


@app.get("/health")
async def health() -> Response:
    pool = POOL.get("pool")
    # A worker that died (out of memory) breaks the pool; the next request would stop the server, so say so now.
    if pool is None or getattr(pool, "_broken", False):
        return JSONResponse({"status": "unavailable"}, status_code=503)
    return JSONResponse({"status": "ok"})


@app.get("/metrics")
async def prometheus_metrics() -> Response:
    return Response(METRICS.render(), media_type=CONTENT_TYPE)


@app.middleware("http")
async def count_requests(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
    path = request.url.path
    if not METRICS.counted(path):
        return await call_next(request)
    METRICS.arrived()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        METRICS.responded(path, request.method, status_code)


@app.post("/v1/chat/completions")
def chat_completions(request: ChatCompletionRequest) -> dict[str, Any]:
    with METRICS.running():
        content, prompt_tokens, generation_tokens = _answer(request)
    METRICS.succeeded(prompt_tokens, generation_tokens)
    return _completion(request.model, content)


def _answer(request: ChatCompletionRequest) -> tuple[str, int, int]:
    """The reply, its text prompt tokens and its generated tokens."""
    image, task = _extract_image_and_task(request.messages)
    if image is None:
        # 200, not 400: LiteLLM's health check and "Test connection" send text only.
        return NO_IMAGE_REPLY, 0, 0

    try:
        future, fresh = _once(image, task)
        caption, prompt_tokens, generation_tokens = future.result()
    except BrokenProcessPool:
        # A worker died (out of memory): no later request could be served, so stop and let Docker restart us.
        os._exit(1)
    # An answer taken from an identical request read and generated no tokens of its own.
    return (caption, prompt_tokens, generation_tokens) if fresh else (caption, 0, 0)


# Identical requests are answered once: the same image with the same task gives the same caption (beam search, no
# sampling). A region caption is one: Florence-2 has no region prompt, so it captions the whole frame again.
RECENT: OrderedDict[tuple[str, str], concurrent.futures.Future[tuple[str, int, int]]] = OrderedDict()
RECENT_MAX = 1024
RECENT_LOCK = threading.Lock()


def _once(image: Image.Image, task: str) -> tuple[concurrent.futures.Future[tuple[str, int, int]], bool]:
    """The caption of (image, task): one already asked for (done or running), or a new one from a worker
    (then True)."""
    key = (hashlib.sha256(image.tobytes()).hexdigest() + f"{image.mode}{image.size}", task)
    with RECENT_LOCK:
        if (found := RECENT.get(key)) is not None and not (
            found.done() and (found.cancelled() or found.exception() is not None)
        ):
            RECENT.move_to_end(key)
            return found, False
        RECENT.pop(key, None)  # a failed one is asked for again, as the newest
        RECENT[key] = future = POOL["pool"].submit(_caption, image, task)
        while len(RECENT) > RECENT_MAX:
            RECENT.popitem(last=False)
    return future, True


def _caption(image: Image.Image, task: str) -> tuple[str, int, int]:
    """In a worker process, with its model: the caption, its text prompt tokens and its generated tokens."""
    processor, model = WORKER["processor"], WORKER["model"]
    inputs = processor(text=task, images=image, return_tensors="pt")
    with torch.no_grad():
        # transformers 5's GenerativePreTrainedModel protocol rejects its own Florence-2 class; it runs fine.
        generated_ids = model.generate(  # pyright: ignore[reportAttributeAccessIssue]
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=MAX_NEW_TOKENS,
            num_beams=3,
            do_sample=False,
        )
    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
    parsed = processor.post_process_generation(generated_text, task=task, image_size=image.size)
    # The decoder output starts with its start token, which is not generated.
    generated = max(int(generated_ids.shape[-1]) - 1, 0)
    return str(parsed.get(task, parsed)), int(inputs["input_ids"].shape[-1]), generated


def _completion(model_name: str, content: str) -> dict[str, Any]:
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }
