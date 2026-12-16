#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Report what an OpenAI-compatible inference gateway actually serves.

**Run this against your gateway instead of waiting for a meeting.** Connecting a gateway needs a base
URL, an auth scheme, and per-capability model names from the team that hosts it, and the sharpest
part of that question — whether the gateway serves
`POST /v1/audio/transcriptions` at all — is answerable in one command once you have a URL and a key.

**This is the only network-enabled thing in this repository that talks to the endpoint, it is run by
an operator by hand, and no gate depends on it.** Nothing in CI, no test, and no tool invokes it.

    MEDIA_MCP_INFERENCE_BASE_URL=https://gateway.example/v1 \\
    MEDIA_MCP_INFERENCE_API_KEY=... \\
    MEDIA_MCP_INFERENCE_VISION_MODEL=some-vlm \\
    MEDIA_MCP_INFERENCE_TRANSCRIBE_MODEL=some-asr \\
    .venv/bin/python scripts/probe_inference_endpoint.py

By default it sends no request that costs model compute: it lists models and asks each route whether it
exists by posting an empty body, where only a 404 means "not served". Pass `--call-model` to
additionally send one tiny real captioning request, which does cost a little.
"""

from __future__ import annotations

import argparse
import base64
import os
import sys

import anyio

from media_mcp.configuration import ConfigurationError, ServerConfiguration
from media_mcp.inference.client import (
    AUDIO_TRANSCRIPTIONS_PATH,
    CHAT_COMPLETIONS_PATH,
    HttpInferenceClient,
    InferenceFailure,
    VisionRequest,
)
from media_mcp.inference.endpoint import InferenceEndpoint

# A 1x1 white PNG. Small enough that a captioning call over it costs almost nothing, and valid enough
# that a rejection is about the endpoint rather than about the bytes.
_ONE_PIXEL_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFAAH/q842iQAAAABJRU5ErkJggg=="
)


def _endpoint_from_environment() -> InferenceEndpoint:
    """Reuse the server's own configuration boundary, so the probe validates what the server would.

    A probe with its own looser parsing could report a gateway as usable that the server would then
    refuse at startup, which is the one way this script could actively mislead.
    """
    environment = dict(os.environ)
    # The workspace root is irrelevant here but required by the server's configuration; point it at a
    # directory that certainly exists rather than inventing a second parser for the endpoint alone.
    environment.setdefault("MEDIA_MCP_WORKSPACE_ROOT", os.getcwd())
    endpoint = ServerConfiguration.from_environment(environment).inference_endpoint
    if endpoint is None:
        raise ConfigurationError(
            "set MEDIA_MCP_INFERENCE_BASE_URL and MEDIA_MCP_INFERENCE_VISION_MODEL to probe a gateway"
        )
    return endpoint


async def _probe(endpoint: InferenceEndpoint, *, call_model: bool) -> list[str]:
    lines = [f"gateway: {endpoint.base_url}", f"credential: {'sent' if endpoint.api_key else 'none'}"]
    async with HttpInferenceClient(endpoint) as client:
        report = await client.probe()
        if report.models_endpoint_available:
            lines.append(f"GET models: served, advertising {len(report.models)}")
            lines.extend(f"  - {name}" for name in report.models)
            if report.missing_models:
                lines.append("  CONFIGURED BUT NOT ADVERTISED: " + ", ".join(report.missing_models))
        else:
            lines.append(f"GET models: NOT served — {report.notes[0] if report.notes else 'no detail'}")

        for path in (CHAT_COMPLETIONS_PATH, AUDIO_TRANSCRIPTIONS_PATH):
            served = await client.route_exists(path)
            lines.append(f"POST {path}: {'served' if served else 'NOT served'}")

        if call_model:
            lines.append(_caption_attempt(await _try_caption(client)))
    return lines


async def _try_caption(client: HttpInferenceClient) -> str | InferenceFailure:
    try:
        result = await client.describe_image(
            VisionRequest(
                prompt="Reply with the single word: ok",
                image_bytes=_ONE_PIXEL_PNG,
                media_type="image/png",
            )
        )
    except InferenceFailure as failure:
        return failure
    return f"answered by {result.model}: {result.text[:80]!r}"


def _caption_attempt(outcome: str | InferenceFailure) -> str:
    if isinstance(outcome, InferenceFailure):
        return f"one real captioning call: FAILED — {outcome.code}: {outcome}"
    return f"one real captioning call: {outcome}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--call-model",
        action="store_true",
        help="also send one tiny real captioning request, which costs a little model compute",
    )
    arguments = parser.parse_args(argv)
    try:
        endpoint = _endpoint_from_environment()
    except ConfigurationError as error:
        print(f"configuration: {error}", file=sys.stderr)
        return 2
    for line in anyio.run(lambda: _probe(endpoint, call_model=arguments.call_model)):
        print(line)
    print(
        "\nRecord this with the gateway's connection settings, together with the answer to"
        "\nwhether structured output (JSON mode or a response schema) is supported — the probe cannot"
        "\ntell you that without knowing which model to ask."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
