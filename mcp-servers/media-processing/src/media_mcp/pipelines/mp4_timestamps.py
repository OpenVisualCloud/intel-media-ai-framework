# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Make a muxed MP4 byte-reproducible by removing the one thing in it that is not.

`mp4mux` stamps the wall clock into the `creation_time` and `modification_time` of every `mvhd`,
`tkhd` and `mdhd` it writes. Nothing else it produces varies between runs: two remuxes of the same
range in the pinned image differ in exactly six bytes, one per field, and only in the low byte when
the runs are seconds apart.

**Six bytes were enough to break repeating a call.** Both remuxers, `clip_video` and `chunk_video`,
run every file they publish through this. The artifact store names a clip from its request
rather than its content and refuses to overwrite one whose bytes disagree, so a second `clip_video`
over a range already published failed with `ARTIFACT_WRITE_FAILED` — measured, and the reason this
exists. Zeroing the fields is what makes the store's own replay path apply, and it costs nothing a
caller can see: the times describe when the mux ran, which the artifact's provenance record already
says, and a player reads duration from `mvhd.duration`, untouched here.

The muxer offers no property for this, so it is done to the bytes afterwards. Only the header boxes
are rewritten and the file's length never changes, so this is not a remux.
"""

from __future__ import annotations

import struct
from pathlib import Path

#: The boxes whose first two fields after `version`/`flags` are the two times.
_TIMED_BOXES = frozenset({b"mvhd", b"tkhd", b"mdhd"})
#: The boxes that hold them, and so have to be descended into.
_CONTAINER_BOXES = frozenset({b"moov", b"trak", b"mdia"})
_HEADER_SIZE = 8
#: `version` and `flags`, between the box header and the first timestamp.
_VERSION_AND_FLAGS = 4


def normalise_mp4_timestamps(path: Path) -> bool:
    """Zero every creation and modification time in `path`, in place, reporting whether it found any.

    **False means the file has no `moov`, which is not this function's problem to raise about.** A muxer
    writes `moov` last, so a clip whose graph was cancelled or ran out of time has bytes and no header —
    and raising here would replace `UNSUPPORTED_MEDIA`, which is the registered code for a file that
    cannot be opened and the right diagnosis, with an exception about timestamps.
    """
    data = bytearray(path.read_bytes())
    if not _rewrite(data, 0, len(data)):
        return False
    path.write_bytes(bytes(data))
    return True


def _rewrite(data: bytearray, start: int, end: int) -> bool:
    """Zero the times in every timed box between `start` and `end`, returning whether any was found."""
    found = False
    offset = start
    while offset + _HEADER_SIZE <= end:
        size, kind = struct.unpack_from(">I4s", data, offset)
        if size == 1:
            # A 64-bit `largesize` follows the header; the body starts after it.
            if offset + 16 > end:
                return found
            size = struct.unpack_from(">Q", data, offset + _HEADER_SIZE)[0]
            body = offset + 16
        else:
            body = offset + _HEADER_SIZE
        if size == 0:
            size = end - offset
        if size < _HEADER_SIZE or offset + size > end:
            return found
        if kind in _TIMED_BOXES:
            _zero_times(data, body)
            found = True
        elif kind in _CONTAINER_BOXES:
            found = _rewrite(data, body, offset + size) or found
        offset += size
    return found


def _zero_times(data: bytearray, body: int) -> None:
    """Zero the two times a `version` byte's width apart, 32-bit in version 0 and 64-bit in version 1."""
    width = 8 if data[body] == 1 else 4
    first = body + _VERSION_AND_FLAGS
    data[first : first + 2 * width] = bytes(2 * width)
