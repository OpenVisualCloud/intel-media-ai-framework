# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`normalise_mp4_timestamps` on a real muxed file.

`mp4mux` stamps the wall clock into every `mvhd`, `tkhd` and `mdhd` it writes, so two clips of the
same range differ in six bytes and nothing else. The artifact store names a clip from its request and
refuses to overwrite one whose bytes disagree, so those six bytes turned a second identical
`clip_video` call into `ARTIFACT_WRITE_FAILED` — measured, and the reason this module exists.
"""

from __future__ import annotations

import shutil
import struct
from pathlib import Path

import pytest

from media_mcp.pipelines.mp4_timestamps import normalise_mp4_timestamps

FIXTURE = Path(__file__).resolve().parents[1] / "media" / "h264-aac-2s.mp4"


def _timestamp_fields(data: bytes) -> list[int]:
    """Every creation and modification time in the file's `mvhd`, `tkhd` and `mdhd` boxes."""
    found: list[int] = []

    def walk(start: int, end: int) -> None:
        offset = start
        while offset + 8 <= end:
            size, kind = struct.unpack_from(">I4s", data, offset)
            if size == 0:
                size = end - offset
            if size < 8:
                return
            body = offset + 8
            if kind in (b"mvhd", b"tkhd", b"mdhd"):
                version = data[body]
                width = 8 if version == 1 else 4
                form = ">Q" if width == 8 else ">I"
                found.append(struct.unpack_from(form, data, body + 4)[0])
                found.append(struct.unpack_from(form, data, body + 4 + width)[0])
            elif kind in (b"moov", b"trak", b"mdia"):
                walk(body, offset + size)
            offset += size

    walk(0, len(data))
    return found


def _timestamp_byte_offsets(data: bytes) -> set[int]:
    """Every byte the two times occupy, so "nothing else moved" can be stated exactly."""
    offsets: set[int] = set()

    def walk(start: int, end: int) -> None:
        offset = start
        while offset + 8 <= end:
            size, kind = struct.unpack_from(">I4s", data, offset)
            if size == 0:
                size = end - offset
            if size < 8:
                return
            body = offset + 8
            if kind in (b"mvhd", b"tkhd", b"mdhd"):
                width = 8 if data[body] == 1 else 4
                offsets.update(range(body + 4, body + 4 + 2 * width))
            elif kind in (b"moov", b"trak", b"mdia"):
                walk(body, offset + size)
            offset += size

    walk(0, len(data))
    return offsets


def test_the_fixture_carries_wall_clock_timestamps_before_normalisation() -> None:
    # Guards the test itself: a fixture already at zero would make every assertion below vacuous.
    assert any(value != 0 for value in _timestamp_fields(FIXTURE.read_bytes()))


def test_normalisation_zeroes_every_creation_and_modification_time(tmp_path: Path) -> None:
    target = tmp_path / "clip.mp4"
    shutil.copyfile(FIXTURE, target)

    assert normalise_mp4_timestamps(target) is True

    assert _timestamp_fields(target.read_bytes()) == [0] * len(_timestamp_fields(FIXTURE.read_bytes()))


def test_only_the_timestamp_fields_move(tmp_path: Path) -> None:
    """The media itself is untouched, so this is a header rewrite rather than a remux.

    The expectation is derived rather than counted: this fixture carries two tracks, so five timed
    boxes, and a one-track clip carries three. Hardcoding either number would make the test agree with
    whichever file it was written against.
    """
    target = tmp_path / "clip.mp4"
    shutil.copyfile(FIXTURE, target)
    before = FIXTURE.read_bytes()

    normalise_mp4_timestamps(target)

    after = target.read_bytes()
    assert len(after) == len(before)
    differing = {index for index in range(len(before)) if before[index] != after[index]}
    assert differing, "the fixture was already normalised"
    assert differing <= _timestamp_byte_offsets(before)


def test_normalisation_is_idempotent(tmp_path: Path) -> None:
    target = tmp_path / "clip.mp4"
    shutil.copyfile(FIXTURE, target)

    normalise_mp4_timestamps(target)
    once = target.read_bytes()
    normalise_mp4_timestamps(target)

    assert target.read_bytes() == once


@pytest.mark.security
def test_a_file_with_no_moov_is_reported_rather_than_raised_about(tmp_path: Path) -> None:
    """A muxer writes `moov` last, so this is what a cancelled or timed-out clip looks like.

    Raising here would replace `UNSUPPORTED_MEDIA` — the registered code for a file that cannot be
    opened, and the right diagnosis — with an exception about timestamps.
    """
    target = tmp_path / "truncated.mp4"
    target.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64)
    before = target.read_bytes()

    assert normalise_mp4_timestamps(target) is False
    assert target.read_bytes() == before, "a file it cannot normalise is left alone"
