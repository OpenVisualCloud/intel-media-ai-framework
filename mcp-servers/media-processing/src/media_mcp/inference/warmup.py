"""One small call per hosted model at startup, so the first real call already has a measured deadline.

Without a measurement a call gets the deadline ceiling (`media_mcp.inference.speed`). Measuring once at startup
replaces that with this machine's own speed, and warms the model: the first request a vLLM model on CPU serves
is the slowest. Opt-in (`MEDIA_MCP_INFERENCE_WARMUP=1`), run in the background, skipped for a model that already
has measurements, and never able to fail startup: a model that does not answer is reported on stderr and its
first real call simply gets the ceiling.

The inputs are synthetic and stay in this process: noise images, one per request in flight, all different, so an
endpoint that answers identical requests once still runs the model for each; and ten seconds of quiet noise for
speech. Nothing is stored except how long the calls took.
"""

from __future__ import annotations

import io
import sys
import wave
from collections.abc import Callable

import cv2
import numpy as np
from anyio import create_task_group, current_time

from media_mcp.inference.client import (
    HttpInferenceClient,
    SilentAudio,
    TranscriptionRequest,
    VisionRequest,
)
from media_mcp.inference.endpoint import HostedModel, InferenceEndpoint
from media_mcp.inference.prompts import caption_prompt_profile, vision_family
from media_mcp.inference.speed import Observation, SpeedBook, speed_key

#: How long the synthetic speech is, in seconds: long enough to be timed like a real piece, short enough not to
#: hold a speech model for long at startup.
WARMUP_AUDIO_SECONDS = 10

#: The default caption prompt, as each model's family reads it, which is what a real call sends.
_CAPTION_PROMPT = "frame-caption-v2"


def synthetic_jpeg(seed: int, width: int = 640, height: int = 360) -> bytes:
    """A noise image, different for every seed, encoded as the JPEG a published frame would be."""
    pixels = np.random.default_rng(seed).integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    return cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


def synthetic_wav(seconds: int = WARMUP_AUDIO_SECONDS, rate: int = 16_000) -> bytes:
    """Quiet noise as mono 16 kHz 16-bit PCM, the format `extract_audio` publishes."""
    samples = (np.random.default_rng(0).normal(0, 300, size=seconds * rate)).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)  # pylint: disable=no-member  # mode "wb" opens a Wave_write
        writer.setsampwidth(2)  # pylint: disable=no-member
        writer.setframerate(rate)  # pylint: disable=no-member
        writer.writeframes(samples.tobytes())  # pylint: disable=no-member
    return buffer.getvalue()


async def warm_up_vision(
    endpoint: InferenceEndpoint,
    speed: SpeedBook,
    concurrency_for: Callable[[str], int],
    open_client: Callable[[InferenceEndpoint], HttpInferenceClient] = HttpInferenceClient,
    *,
    timeout_seconds: float = 3600.0,
) -> None:
    """Time one batch per vision model that has no measurement yet, as many images as it takes at once."""
    for choice in endpoint.vision_choices:
        concurrency = concurrency_for(choice.name)
        key = speed_key("caption_image", choice.model, concurrency=concurrency)
        if speed.estimate(key) is not None:
            continue
        profile = caption_prompt_profile(_CAPTION_PROMPT, vision_family(choice.model))
        started = current_time()
        try:
            async with open_client(endpoint) as client, create_task_group() as group:
                for seed in range(concurrency):
                    group.start_soon(_describe, client, choice, profile, seed, timeout_seconds)
        except Exception as error:  # pylint: disable=broad-exception-caught  # a warm-up must never fail startup
            _report(choice, error)
            continue
        speed.record(key, Observation(concurrency, current_time() - started))


async def warm_up_speech(
    endpoint: InferenceEndpoint,
    speed: SpeedBook,
    open_client: Callable[[InferenceEndpoint], HttpInferenceClient] = HttpInferenceClient,
    *,
    timeout_seconds: float = 3600.0,
) -> None:
    """Time one short transcription per speech model that has no measurement yet."""
    audio = synthetic_wav()
    for choice in endpoint.transcribe_choices:
        key = speed_key("transcribe_audio", choice.model)
        if speed.estimate(key) is not None:
            continue
        request = TranscriptionRequest(
            artifact_id="warm-up",
            audio_bytes=audio,
            duration_ns=WARMUP_AUDIO_SECONDS * 1_000_000_000,
            model=choice.model,
        )
        started = current_time()
        try:
            async with open_client(endpoint) as client:
                # Up to the deadline ceiling: a cold large model is exactly the slow first call this measures.
                await client.transcribe(request, timeout_seconds=timeout_seconds)
        except SilentAudio:
            pass  # Noise holds no speech, and hearing none took as long as listening.
        except Exception as error:  # pylint: disable=broad-exception-caught  # a warm-up must never fail startup
            _report(choice, error)
            continue
        speed.record(key, Observation(WARMUP_AUDIO_SECONDS, current_time() - started))


async def _describe(  # pylint: disable=too-many-arguments,too-many-positional-arguments  # one task's inputs
    client: HttpInferenceClient, choice: HostedModel, profile, seed: int, timeout_seconds: float
) -> None:
    await client.describe_image(
        VisionRequest(
            prompt=profile.text,
            image_bytes=synthetic_jpeg(seed),
            media_type="image/jpeg",
            model=choice.model,
            max_tokens=profile.max_tokens,
            temperature=profile.temperature,
        ),
        timeout_seconds=timeout_seconds,
    )


def _report(choice: HostedModel, error: Exception) -> None:
    if isinstance(error, ExceptionGroup) and error.exceptions:
        error = error.exceptions[0]
    code = getattr(error, "code", type(error).__name__)
    print(f"media-mcp: warm-up of {choice.name} ({choice.model}) did not finish: {code}", file=sys.stderr)
