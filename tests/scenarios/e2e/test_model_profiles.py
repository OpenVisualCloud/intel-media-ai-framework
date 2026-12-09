# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Choosing the speech and vision model per call, against the installed models.

Every scenario reads what the stack offers from `media://inference/profiles` and checks it against
`mcp-servers/.env`, then drives real models through `caption_image` and `transcribe_audio`. With one model of a
kind installed, the scenarios that need two say so and skip: install a second with
`IMF_MODELS=...,openai/whisper-large-v3-turbo ./installation.sh` (or `Qwen/Qwen3-VL-30B-A3B-Instruct` for vision).
"""

from __future__ import annotations

import json
import math
import time
from typing import Any

import pytest

from maif_tests.config import MCP_ENV, read_env_file
from maif_tests.expect import ok
from maif_tests.wait import retry_capacity, timeout_scale

PROFILES_URI = "media://inference/profiles"
SCENE = "h264-omz-crossroad-1f.mp4"  # one real street frame, 1280x434
MANY_FRAMES = "h264-bframes-4s.mp4"  # 120 frames, for a batch the measured speed cannot fit
SPEECH = "h264-aac-2s.mp4"


def _profiles(mcp) -> dict[str, Any]:
    return json.loads(mcp.processing.read_resource(PROFILES_URI))


def _configured(stack, name: str) -> list[tuple[str, str]]:
    """The `name=model` pairs the installer wrote, in order, or [] when the list is not set."""
    raw = read_env_file(stack.config.checkout / MCP_ENV).get(name, "").strip()
    return [tuple(entry.strip().split("=", 1)) for entry in raw.split(",") if entry.strip()]  # type: ignore[misc]


def _names(document: dict[str, Any], tool: str) -> list[str]:
    return [profile["name"] for profile in document.get(tool, {}).get("profiles", [])]


def _source(staged) -> dict[str, str]:
    return {"uri": staged.uri, "expected_sha256": staged.sha256}


def _frames(mcp, staged, *, key: str, interval_ns: int, end_ns: int, max_frames: int) -> list[dict[str, str]]:
    sampled = ok(
        retry_capacity(
            lambda: mcp.processing.call(
                "sample_frames",
                {
                    "idempotency_key": key,
                    "source": _source(staged),
                    "options": {
                        "source_range": {"time_domain": "source", "start_ns": 0, "end_ns": end_ns},
                        "mode": "interval",
                        "interval_ns": interval_ns,
                        "max_frames": max_frames,
                        "stream_index": 0,
                    },
                    "execution": {"quality_profile": "balanced"},
                },
            )
        )
    )
    return [
        {"artifact_uri": frame["artifact"]["uri"], "expected_sha256": frame["artifact"]["sha256"]}
        for frame in sampled["data"]["frames"]
    ]


def _caption(
    mcp, images: list[dict[str, Any]], key: str, *, model_profile: str | None = None, timeout_seconds: int | None = None
):
    arguments: dict[str, Any] = {"idempotency_key": key, "images": images}
    if model_profile is not None:
        arguments["options"] = {"model_profile": model_profile}
    if timeout_seconds is not None:
        arguments["execution"] = {"timeout_seconds": timeout_seconds}
    return retry_capacity(lambda: mcp.processing.call("caption_image", arguments), timeout_s=300)


@pytest.fixture(scope="module", name="scene")
def scene_fixture(workspace, mcp, media, module_cleanup) -> list[dict[str, str]]:
    """The street scene's one frame, published once for the module."""
    staged = workspace.stage(media(SCENE), module_cleanup)
    frames = _frames(
        mcp, staged, key=f"profiles-scene-{staged.name}", interval_ns=500_000_000, end_ns=1_000_000_000, max_frames=1
    )
    assert frames, f"sample_frames published no frame of {SCENE}"
    return frames


@pytest.fixture(scope="module", name="speech_audio")
def speech_audio_fixture(workspace, mcp, media, module_cleanup) -> dict[str, str]:
    """The clip's audio as one WAV artifact, published once for the module."""
    staged = workspace.stage(media(SPEECH), module_cleanup)
    extracted = ok(
        retry_capacity(
            lambda: mcp.processing.call(
                "extract_audio",
                {
                    "idempotency_key": f"profiles-audio-{staged.name}",
                    "source": _source(staged),
                    "options": {
                        "source_range": {"time_domain": "source", "start_ns": 0, "end_ns": 2_000_000_000},
                        "stream_index": 0,
                    },
                    "execution": {"quality_profile": "balanced"},
                },
            )
        )
    )
    pieces = [artifact for artifact in extracted.get("artifacts") or [] if artifact["media_type"].startswith("audio/")]
    assert pieces, f"extract_audio published no audio of {SPEECH}"
    return {"artifact_uri": pieces[0]["uri"], "expected_sha256": pieces[0]["sha256"]}


# --- what is offered --------------------------------------------------------------------------------------


@pytest.mark.smoke
def test_the_offered_models_are_the_installed_ones_in_install_order(stack, mcp) -> None:
    document = _profiles(mcp)
    descriptions = mcp.processing.tool_descriptions()

    for tool, setting in (
        ("caption_image", "MEDIA_MCP_INFERENCE_VISION_PROFILES"),
        ("transcribe_audio", "MEDIA_MCP_INFERENCE_TRANSCRIBE_PROFILES"),
    ):
        if tool not in descriptions:
            continue
        offered = document[tool]
        configured = _configured(stack, setting)
        if configured:
            assert [(p["name"], p["model"]) for p in offered["profiles"]] == configured, (
                f"{tool} offers {offered['profiles']} but {MCP_ENV} lists {configured}"
            )
        assert offered["default"] == offered["profiles"][0]["name"]
        assert [p["default"] for p in offered["profiles"]] == [True] + [False] * (len(offered["profiles"]) - 1)
        names = ", ".join(
            f"{name} (default)" if index == 0 else name for index, name in enumerate(_names(document, tool))
        )
        assert f"Models offered as options.model_profile: {names}." in descriptions[tool], (
            f"{tool}'s description does not name what the resource offers"
        )
    assert document["deadline"]["ceiling_seconds"] <= 3600


@pytest.mark.security
@pytest.mark.smoke
def test_an_unknown_model_is_refused_with_the_names_that_would_work(mcp, scene) -> None:
    document = _profiles(mcp)

    refused = _caption(mcp, scene, key=f"profiles-unknown-{time.time_ns()}", model_profile="no-such-model")

    assert refused.is_error and refused.error_code == "ANALYSIS_PROFILE_UNSUPPORTED", refused.text
    assert ", ".join(_names(document, "caption_image")) in refused.text


# --- each model answers, and says so ----------------------------------------------------------------------


@pytest.mark.slow
def test_every_vision_model_captions_the_scene_and_lineage_names_it(mcp, scene) -> None:
    for profile in _profiles(mcp)["caption_image"]["profiles"]:
        result = ok(
            _caption(
                mcp, scene, key=f"profiles-caption-{profile['name']}-{time.time_ns()}", model_profile=profile["name"]
            )
        )

        assert result["status"] == "ok", result.get("error")
        execution = result["execution"]
        assert execution["model_profile"] == profile["name"]
        assert execution["prompt_profile"] == "frame-caption-v2"
        description = result["data"]["observations"][0]["description"]
        assert description and "\n" not in description, f"{profile['name']} gave {description!r}"


@pytest.mark.slow
def test_two_vision_models_give_two_answers_from_two_models(mcp, scene) -> None:
    profiles = _profiles(mcp)["caption_image"]["profiles"]
    if len(profiles) < 2:
        pytest.skip("one vision model is installed; switching needs a second (see the module docstring)")

    answered = {
        profile["name"]: ok(
            _caption(
                mcp, scene, key=f"profiles-switch-{profile['name']}-{time.time_ns()}", model_profile=profile["name"]
            )
        )["execution"]["model"]
        for profile in profiles[:2]
    }

    assert len(set(answered.values())) == 2, f"both names were answered by one model: {answered}"


@pytest.mark.slow
@pytest.mark.quality
def test_a_region_is_described_from_its_own_pixels(mcp, scene) -> None:
    """Florence-2 ignores written region instructions; v2 cuts the region out, so it is described on its own."""
    whole = ok(_caption(mcp, scene, key=f"profiles-whole-{time.time_ns()}"))
    left = [dict(scene[0], region={"x_min": 0.0, "y_min": 0.0, "x_max": 0.5, "y_max": 1.0})]
    region = ok(_caption(mcp, left, key=f"profiles-region-{time.time_ns()}"))

    whole_text = whole["data"]["observations"][0]["description"]
    region_text = region["data"]["observations"][0]["description"]
    assert region_text != whole_text, f"the region was described as the whole frame: {region_text!r}"


@pytest.mark.slow
def test_every_speech_model_transcribes_and_lineage_names_it(mcp, speech_audio) -> None:
    document = _profiles(mcp)
    if "transcribe_audio" not in document:
        pytest.skip("this stack serves no speech model")
    for profile in document["transcribe_audio"]["profiles"]:
        result = ok(
            retry_capacity(
                lambda name=profile["name"]: mcp.processing.call(
                    "transcribe_audio",
                    {
                        "idempotency_key": f"profiles-speech-{name}-{time.time_ns()}",
                        "audio": speech_audio,
                        "options": {"model_profile": name},
                    },
                ),
                timeout_s=300,
            )
        )

        # Silence is a successful empty transcript, so the clip need not hold speech for this to hold.
        assert result["status"] == "ok", result.get("error")
        assert result["execution"]["model_profile"] == profile["name"]


# --- deadlines from measured speed ------------------------------------------------------------------------


@pytest.mark.slow
def test_a_model_that_answered_has_a_measured_speed(mcp, scene) -> None:
    default = _profiles(mcp)["caption_image"]["default"]
    ok(_caption(mcp, scene, key=f"profiles-measure-{time.time_ns()}"))

    measured = next(p for p in _profiles(mcp)["caption_image"]["profiles"] if p["name"] == default)

    assert measured["speed"] is not None, f"{default} answered but has no measured speed"
    assert measured["speed"]["unit"] == "image" and measured["speed"]["seconds_per_unit"] > 0


@pytest.mark.slow
def test_warm_up_measures_every_model_soon_after_startup(stack, mcp) -> None:
    if read_env_file(stack.config.checkout / MCP_ENV).get("MEDIA_MCP_INFERENCE_WARMUP", "").strip() != "1":
        pytest.skip("MEDIA_MCP_INFERENCE_WARMUP is not 1 in mcp-servers/.env")
    deadline = time.monotonic() + 600 * timeout_scale()
    while True:
        document = _profiles(mcp)
        unmeasured = [
            profile["name"]
            for tool in ("caption_image", "transcribe_audio")
            for profile in document.get(tool, {}).get("profiles", [])
            if profile["speed"] is None
        ]
        if not unmeasured or time.monotonic() > deadline:
            break
        time.sleep(5)
    assert not unmeasured, f"still unmeasured ten minutes after startup: {unmeasured}"


@pytest.mark.security
@pytest.mark.slow
def test_a_batch_the_measured_speed_cannot_fit_is_refused_before_any_work(
    workspace, mcp, media, cleanup, scene
) -> None:
    ok(_caption(mcp, scene, key=f"profiles-seed-{time.time_ns()}"))
    default = next(p for p in _profiles(mcp)["caption_image"]["profiles"] if p["default"])
    speed = default["speed"]
    assert speed is not None
    # The fewest images predicted past one second, plus one: the resource rounds both figures to three
    # decimals, and the server decides on the unrounded ones. An overhead of a second or more needs one image.
    needed = (
        max(1, math.floor((1.0 - speed["overhead_seconds"]) / speed["seconds_per_unit"]) + 2)
        if speed["seconds_per_unit"]
        else 0
    )
    if not 0 < needed <= 64:
        pytest.skip(f"{default['name']} describes 64 images within a second here: nothing to refuse")

    staged = workspace.stage(media(MANY_FRAMES), cleanup)
    frames = _frames(
        mcp, staged, key=f"profiles-many-{staged.name}", interval_ns=33_333_333, end_ns=4_000_000_000, max_frames=64
    )
    if len(frames) < needed:
        pytest.skip(f"{needed} images are needed to exceed one second, and only {len(frames)} were sampled")

    started = time.monotonic()
    refused = _caption(mcp, frames[:needed], key=f"profiles-refused-{time.time_ns()}", timeout_seconds=1)

    assert refused.is_error and refused.error_code == "DEADLINE_TOO_SHORT", refused.text
    assert "images fit" in refused.text
    assert time.monotonic() - started < 30, "a refusal is decided before any model work"
