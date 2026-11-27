"""Minimal OpenAI-chat-compatible server for Florence-2, backed by Transformers.

Florence-2 has no native vLLM/OVMS support (custom encoder-decoder architecture,
task-prompt driven I/O rather than free-form chat), so this wraps the HF
reference implementation in just enough of the /v1/chat/completions contract
for LiteLLM's openai/ provider to route to it.
"""

from __future__ import annotations

import base64
import io
import os
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

import requests
import torch
from fastapi import FastAPI, Request, Response
from metrics import CONTENT_TYPE, Metrics
from PIL import Image
from pydantic import BaseModel
from transformers import AutoProcessor, Florence2ForConditionalGeneration

# The checkpoint converted for transformers' built-in Florence-2 class; the microsoft/ one needs
# trust_remote_code, whose bundled code does not load on transformers 5.
MODEL_ID = os.environ.get("MODEL_ID", "florence-community/Florence-2-base")
# Florence-2 is prompted with a task tag (e.g. "<CAPTION>"); anything else
# falls back to this task since the model has no open-ended chat mode.
DEFAULT_TASK = os.environ.get("DEFAULT_TASK", "<MORE_DETAILED_CAPTION>")
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "1024"))

app = FastAPI()
METRICS = Metrics(MODEL_ID, handlers={"/v1/chat/completions"})

processor = AutoProcessor.from_pretrained(MODEL_ID)
model = Florence2ForConditionalGeneration.from_pretrained(MODEL_ID, dtype=torch.float32).eval()


class ChatMessage(BaseModel):
    role: str
    content: Any


class ChatCompletionRequest(BaseModel):
    model: str = MODEL_ID
    messages: list[ChatMessage]


def _load_image(url: str) -> Image.Image:
    if url.startswith("data:"):
        _, _, b64 = url.partition(",")
        raw = base64.b64decode(b64)
    else:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        raw = resp.content
    return Image.open(io.BytesIO(raw)).convert("RGB")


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
                image = _load_image(part["image_url"]["url"])
            elif part_type == "text":
                text = part.get("text", "").strip()
                if text.startswith("<") and ">" in text:
                    task = text

    return image, task


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/metrics")
def prometheus_metrics() -> Response:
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
