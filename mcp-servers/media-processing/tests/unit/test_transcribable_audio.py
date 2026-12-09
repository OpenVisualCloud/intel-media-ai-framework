# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Which audio `transcribe_audio` will send, decided on bytes and nothing else.

A pure policy decision, so it is proved here rather than through a tool call: the interesting part is
the table of what is accepted, and driving that through a server would pay for a workspace, an artifact
store, and a faked gateway to learn what a sample rate is.

The numbers are `extract_audio`'s own output and the format the transcription route was measured
against, so this is where a change to either has to be argued.
"""

import wave
from io import BytesIO

import pytest

from media_mcp.contracts.artifact import ArtifactRef
from media_mcp.pipelines.operation import MediaOperationError
from media_mcp.pipelines.transcribe_audio import (
    require_mappable_audio,
    require_transcribable_audio,
    wave_format_of,
)


def _wav(*, channels: int = 1, sample_rate: int = 16_000, sample_width: int = 2, frames: int = 16) -> bytes:
    buffer = BytesIO()
    with wave.open(buffer, "wb") as opened:
        # pylint: disable=no-member  # mode "wb" opens a Wave_write, which pylint infers as Wave_read
        opened.setnchannels(channels)
        opened.setsampwidth(sample_width)
        opened.setframerate(sample_rate)
        opened.writeframes(b"\x00" * (frames * channels * sample_width))
    return buffer.getvalue()


def _artifact(*, start_ns: int, end_ns: int, discontinuity: bool = False) -> ArtifactRef:
    return ArtifactRef.model_validate(
        {
            "artifact_id": "audio-1",
            "uri": "workspace://artifacts/audio/clip.wav",
            "media_type": "audio/wav",
            "size_bytes": 32_000,
            "sha256": f"sha256:{'a' * 64}",
            "source_range": {
                "start_ns": start_ns,
                "end_ns": end_ns,
                "discontinuity": discontinuity,
            },
        }
    )


def test_the_audio_extract_audio_publishes_is_accepted() -> None:
    """Mono, 16 kHz, 16-bit PCM, read back off the header rather than assumed from a file name."""
    assert wave_format_of(_wav()) == (1, 16_000, 2)
    require_transcribable_audio(_wav())


@pytest.mark.security
@pytest.mark.parametrize(
    "audio_bytes",
    [
        _wav(channels=2),
        _wav(sample_rate=44_100),
        _wav(sample_rate=8_000),
        _wav(sample_width=1),
    ],
    ids=["stereo", "44.1-khz", "8-khz", "8-bit"],
)
def test_audio_in_another_format_is_refused_rather_than_resampled(audio_bytes: bytes) -> None:
    """Refused, not converted. Converting here would put a resampler behind a transcription tool.

    Each of these is audio nothing in this repository has evidence about: the route was measured
    against one format, and a transcript whose timings came from a rate we guessed at would be wrong
    in a way no field of the result could show.
    """
    with pytest.raises(MediaOperationError) as raised:
        require_transcribable_audio(audio_bytes)

    assert raised.value.code == "UNSUPPORTED_MEDIA"
    assert raised.value.retryable is False


@pytest.mark.security
@pytest.mark.parametrize(
    "audio_bytes",
    [b"", b"\xff\xd8\xff-a-jpeg", _wav()[:8], b"RIFF\x00\x00\x00\x00NOTAWAVE"],
    ids=["empty", "a-jpeg", "a-truncated-header", "a-riff-that-is-not-wave"],
)
def test_bytes_that_are_not_a_wav_are_refused_with_the_same_code(audio_bytes: bytes) -> None:
    """One code for "this is not the audio this tool takes", however it fails to be that.

    A truncated header and a JPEG are the same answer to a caller: nothing here can transcribe it.
    Splitting them would invite branching on a distinction that says nothing about what to do next.
    """
    with pytest.raises(MediaOperationError) as raised:
        require_transcribable_audio(audio_bytes)

    assert raised.value.code == "UNSUPPORTED_MEDIA"


def test_the_recorded_span_is_the_duration_the_segments_are_bounded_against() -> None:
    """No header is parsed for a duration, because the artifact already records one.

    `extract_audio` derives its `source_range` end from the sample count at the natural rate, so the
    span *is* the audio's own length — which is what lets one number serve as both the offset the
    segments are moved by and the bound they are checked against.
    """
    assert require_mappable_audio(_artifact(start_ns=38_000_000_000, end_ns=48_000_000_000)) == 10_000_000_000


def test_a_discontinuous_artifact_is_refused_before_a_model_is_asked_anything() -> None:
    """One offset cannot place a segment inside audio that skips.

    The mapper refuses such an artifact too, but only after a reply has been paid for; refusing on the
    record turns wasted model time into an immediate answer.
    """
    with pytest.raises(MediaOperationError) as raised:
        require_mappable_audio(_artifact(start_ns=0, end_ns=10_000_000_000, discontinuity=True))

    assert raised.value.code == "UNSUPPORTED_MEDIA"
