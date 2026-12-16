# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""One small call per hosted model at startup, so the first real call already has a measured deadline.

Without a measurement a call gets the deadline ceiling (`media_mcp.inference.speed`). Measuring once at startup
replaces that with this machine's own speed, and warms the model: the first request a vLLM model on CPU serves
is the slowest. Opt-in (`MEDIA_MCP_INFERENCE_WARMUP=1`), run in the background, skipped for a model that already
has measurements, and never able to fail startup: a model that does not answer is reported on stderr and its
first real call simply gets the ceiling.

**A model that is not up yet is waited for.** This server is usually started before the models it calls have
downloaded or loaded: the installer starts it before waiting for them, and after a reboot the two Compose
projects start in no set order. So a failure that says the endpoint is not ready (`EXTERNAL_UNAVAILABLE`,
`EXTERNAL_RATE_LIMITED`) is retried with a growing pause, for up to `WARMUP_PATIENCE_SECONDS`; any other failure
is reported at once, because asking again would get the same answer. Only the attempt that answered is timed.

The inputs are synthetic and stay in this process: noise images, one per request in flight, all different, so an
endpoint that answers identical requests once still runs the model for each; and ten seconds of quiet noise for
speech. Nothing is stored except how long the calls took.
"""

from __future__ import annotations

import io
import sys
import wave
from collections.abc import Awaitable, Callable

import numpy as np
from anyio import create_task_group, current_time, sleep, to_thread

from media_mcp.inference.client import (
    EXTERNAL_RATE_LIMITED,
    EXTERNAL_UNAVAILABLE,
    HttpInferenceClient,
    SilentAudio,
    TranscriptionRequest,
    VisionRequest,
)
from media_mcp.inference.endpoint import HostedModel, InferenceEndpoint
from media_mcp.inference.prompts import caption_prompt_profile, vision_family
from media_mcp.inference.speed import Observation, SpeedBook, speed_key
from media_mcp.pipelines.jpeg import encode_jpeg

#: How long the synthetic speech is, in seconds: long enough to be timed like a real piece, short enough not to
#: hold a speech model for long at startup.
WARMUP_AUDIO_SECONDS = 10

#: The default caption prompt, as each model's family reads it, which is what a real call sends.
_CAPTION_PROMPT = "frame-caption-v2"

#: How long a model that is not up yet is waited for: the installer's own wait for a first download allows hours,
#: and a 30B model takes longer than that to fetch on a slow link.
WARMUP_PATIENCE_SECONDS = 12 * 3600.0

#: The first pause before asking a model that is not up yet again; it doubles up to `_RETRY_MAX_SECONDS`.
WARMUP_RETRY_SECONDS = 5.0
_RETRY_MAX_SECONDS = 60.0

#: The failures that mean "not ready yet" rather than "will never answer this".
_NOT_READY = frozenset({EXTERNAL_UNAVAILABLE, EXTERNAL_RATE_LIMITED})


def synthetic_jpeg(seed: int, width: int = 640, height: int = 360) -> bytes:
    """A noise image, different for every seed, encoded as the JPEG a published frame would be."""
    pixels = np.random.default_rng(seed).integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    return encode_jpeg(pixels)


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


async def warm_up_vision(  # pylint: disable=too-many-arguments  # the timing knobs are keyword-only
    endpoint: InferenceEndpoint,
    speed: SpeedBook,
    concurrency_for: Callable[[str], int],
    open_client: Callable[[InferenceEndpoint], HttpInferenceClient] = HttpInferenceClient,
    *,
    timeout_seconds: float = 3600.0,
    patience_seconds: float = WARMUP_PATIENCE_SECONDS,
    retry_seconds: float = WARMUP_RETRY_SECONDS,
) -> None:
    """Time one batch per vision model that has no measurement yet, as many images as it takes at once."""
    for choice in endpoint.vision_choices:
        concurrency = concurrency_for(choice.name)
        key = speed_key("caption_image", choice.model, concurrency=concurrency)
        if speed.estimate(key) is not None:
            continue
        profile = caption_prompt_profile(_CAPTION_PROMPT, vision_family(choice.model))
        # Encoded before timing and off the event loop: neither the encoding nor a stalled /health is the model.
        images = [await to_thread.run_sync(synthetic_jpeg, seed) for seed in range(concurrency)]

        async def batch(choice: HostedModel = choice, profile=profile, images: list[bytes] = images) -> None:
            async with open_client(endpoint) as client, create_task_group() as group:
                for image in images:
                    group.start_soon(_describe, client, choice, profile, image, timeout_seconds)

        seconds = await _timed(choice, batch, patience_seconds=patience_seconds, retry_seconds=retry_seconds)
        if seconds is not None:
            speed.record(key, Observation(concurrency, seconds))


async def warm_up_speech(  # pylint: disable=too-many-arguments  # the timing knobs are keyword-only
    endpoint: InferenceEndpoint,
    speed: SpeedBook,
    open_client: Callable[[InferenceEndpoint], HttpInferenceClient] = HttpInferenceClient,
    *,
    timeout_seconds: float = 3600.0,
    patience_seconds: float = WARMUP_PATIENCE_SECONDS,
    retry_seconds: float = WARMUP_RETRY_SECONDS,
) -> None:
    """Time one short transcription per speech model that has no measurement yet."""
    audio = await to_thread.run_sync(synthetic_wav)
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

        async def transcribe(request: TranscriptionRequest = request) -> None:
            try:
                async with open_client(endpoint) as client:
                    # Up to the deadline ceiling: a cold large model is exactly the slow first call this measures.
                    await client.transcribe(request, timeout_seconds=timeout_seconds)
            except SilentAudio:
                pass  # Noise holds no speech, and hearing none took as long as listening.

        seconds = await _timed(choice, transcribe, patience_seconds=patience_seconds, retry_seconds=retry_seconds)
        if seconds is not None:
            speed.record(key, Observation(WARMUP_AUDIO_SECONDS, seconds))


async def _timed(
    choice: HostedModel,
    attempt: Callable[[], Awaitable[None]],
    *,
    patience_seconds: float,
    retry_seconds: float,
) -> float | None:
    """How long the attempt that answered took, asking again while the model is not ready; None if none did."""
    give_up_at = current_time() + patience_seconds
    pause = retry_seconds
    waiting = False
    while True:
        started = current_time()
        try:
            await attempt()
            return current_time() - started
        except Exception as error:  # pylint: disable=broad-exception-caught  # a warm-up must never fail startup
            failure = _first(error)
            if getattr(failure, "code", None) not in _NOT_READY or current_time() + pause > give_up_at:
                _report(choice, failure)
                return None
            if not waiting:
                print(f"media-mcp: warm-up of {choice.name} ({choice.model}) is waiting for it", file=sys.stderr)
                waiting = True
        await sleep(max(pause, getattr(failure, "retry_after_seconds", None) or 0.0))
        pause = min(pause * 2, _RETRY_MAX_SECONDS)


async def _describe(  # pylint: disable=too-many-arguments,too-many-positional-arguments  # one task's inputs
    client: HttpInferenceClient, choice: HostedModel, profile, image: bytes, timeout_seconds: float
) -> None:
    await client.describe_image(
        VisionRequest(
            prompt=profile.text,
            image_bytes=image,
            media_type="image/jpeg",
            model=choice.model,
            max_tokens=profile.max_tokens,
            temperature=profile.temperature,
        ),
        timeout_seconds=timeout_seconds,
    )


def _first(error: BaseException) -> BaseException:
    """The failure inside a task group's `ExceptionGroup`: the first one, which is what is reported."""
    while isinstance(error, BaseExceptionGroup) and error.exceptions:
        error = error.exceptions[0]
    return error


def _report(choice: HostedModel, error: BaseException) -> None:
    code = getattr(error, "code", type(error).__name__)
    print(f"media-mcp: warm-up of {choice.name} ({choice.model}) did not finish: {code}", file=sys.stderr)
