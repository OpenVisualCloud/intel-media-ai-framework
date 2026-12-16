# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Change when one audio packet of a committed MP4 is presented, without touching a single media byte.

**Why a byte edit rather than a generated file.** The timing faults real downloads carry are made by
remuxers, not encoders: yt-dlp merging YouTube's Opus-in-WebM into MP4 writes whole-millisecond
timestamps, so one packet lasts 1 ms longer than its samples and every later packet starts 1 ms late.
That fault lives entirely in the audio track's time-to-sample table (`stts`), so lengthening one entry
there reproduces it on any committed fixture. The result is exact and needs no encoder in the test.

Only `stts` changes, plus what has to move with it: the sizes of its enclosing boxes and, because the
fixtures put `moov` before `mdat`, every chunk offset. The declared track and movie durations are left
as they were, so the shifted tail runs past them by the inserted ticks at most. Every caller here asks
for a range inside the declared duration, so no request reaches that tail.
"""

import struct
from collections.abc import Callable

#: Boxes whose bodies are themselves boxes, on the path from `moov` to the sample tables.
_CONTAINERS = frozenset({b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts"})


def _boxes(data: bytes | bytearray, start: int, end: int):
    """Each (kind, offset, size) directly inside `[start, end)`."""
    position = start
    while position < end:
        size, kind = struct.unpack_from(">I4s", data, position)
        assert size >= 8, "64-bit and to-the-end box sizes are not used by the committed fixtures"
        yield kind, position, size
        position += size


def _child(data: bytes | bytearray, parent: int, kind: bytes) -> int:
    parent_size = struct.unpack_from(">I", data, parent)[0]
    for found, offset, _ in _boxes(data, parent + 8, parent + parent_size):
        if found == kind:
            return offset
    raise AssertionError(f"no {kind!r} box inside the box at {parent}")


def _sound_track_path(data: bytes | bytearray) -> list[int]:
    """Offsets of moov, trak, mdia, minf and stbl for the one sound track."""
    moov = next(offset for kind, offset, _ in _boxes(data, 0, len(data)) if kind == b"moov")
    moov_size = struct.unpack_from(">I", data, moov)[0]
    for kind, trak, _ in _boxes(data, moov + 8, moov + moov_size):
        if kind != b"trak":
            continue
        mdia = _child(data, trak, b"mdia")
        handler = _child(data, mdia, b"hdlr")
        # hdlr: header, version and flags, pre-defined, then the handler type.
        if data[handler + 16 : handler + 20] == b"soun":
            minf = _child(data, mdia, b"minf")
            return [moov, trak, mdia, minf, _child(data, minf, b"stbl")]
    raise AssertionError("the file has no sound track")


def with_audio_durations(data: bytes, rewrite: Callable[[list[int]], list[int]]) -> bytes:
    """`data` with its audio packets' durations replaced by `rewrite(durations)`, one per packet.

    Durations are in the audio track's own timescale, 48 000 per second in the committed fixtures. A
    duration longer than the packet's samples leaves a gap after it, and rounding the running
    timestamps leaves jitter. Neither changes a decoded sample.
    """
    edited = bytearray(data)
    path = _sound_track_path(edited)
    stts = _child(edited, path[-1], b"stts")
    old_size, entry_count = struct.unpack_from(">I", edited, stts)[0], struct.unpack_from(">I", edited, stts + 12)[0]
    durations: list[int] = []
    for index in range(entry_count):
        count, delta = struct.unpack_from(">II", edited, stts + 16 + 8 * index)
        durations.extend([delta] * count)
    rewritten = rewrite(list(durations))
    assert len(rewritten) == len(durations) and all(delta > 0 for delta in rewritten), (
        "one positive duration per packet"
    )

    runs: list[list[int]] = []
    for delta in rewritten:
        if runs and runs[-1][1] == delta:
            runs[-1][0] += 1
        else:
            runs.append([1, delta])
    body = struct.pack(">II", 0, len(runs)) + b"".join(struct.pack(">II", *run) for run in runs)
    new_stts = struct.pack(">I4s", 8 + len(body), b"stts") + body
    growth = len(new_stts) - old_size
    edited[stts : stts + old_size] = new_stts
    for box in path:
        struct.pack_into(">I", edited, box, struct.unpack_from(">I", edited, box)[0] + growth)

    moov = path[0]
    mdat = next(offset for kind, offset, _ in _boxes(edited, 0, len(edited)) if kind == b"mdat")
    if mdat > moov:
        _shift_chunk_offsets(edited, moov, growth)
    return bytes(edited)


def with_audio_gap(data: bytes, packet: int, extra_ticks: int) -> bytes:
    """`data` with audio packet `packet` (from 0) lasting `extra_ticks` longer than its samples.

    Every later packet then starts `extra_ticks` late, which leaves a gap in the audio timestamps that
    no decoded sample fills. 48 ticks is 1 ms and 3 ticks is one 16 kHz output sample.
    """

    def lengthened(durations: list[int]) -> list[int]:
        assert 0 <= packet < len(durations), f"the sound track has {len(durations)} packets"
        durations[packet] += extra_ticks
        return durations

    return with_audio_durations(data, lengthened)


def with_audio_timestamps_rounded(data: bytes, ticks: int) -> bytes:
    """`data` with every audio timestamp rounded to a multiple of `ticks`, as a coarse clock stamps them.

    48 ticks rounds to whole milliseconds, as WebM's timestamps do. Each packet then starts up to half
    a millisecond early or late, but the timeline as a whole neither gains nor loses time.
    """

    def rounded(durations: list[int]) -> list[int]:
        starts = [0]
        for delta in durations:
            starts.append(starts[-1] + delta)
        snapped = [round(start / ticks) * ticks for start in starts]
        return [after - before for before, after in zip(snapped, snapped[1:])]

    return with_audio_durations(data, rounded)


def _shift_chunk_offsets(data: bytearray, box: int, growth: int) -> None:
    """Move every chunk offset under `box` by `growth`, as the media bytes after `moov` just moved."""
    size = struct.unpack_from(">I", data, box)[0]
    for kind, offset, _ in _boxes(data, box + 8, box + size):
        if kind in _CONTAINERS:
            _shift_chunk_offsets(data, offset, growth)
        elif kind == b"co64":
            raise AssertionError("64-bit chunk offsets are not used by the committed fixtures")
        elif kind == b"stco":
            for index in range(struct.unpack_from(">I", data, offset + 12)[0]):
                entry = offset + 16 + 4 * index
                struct.pack_into(">I", data, entry, struct.unpack_from(">I", data, entry)[0] + growth)


def with_audio_media_time(data: bytes, ticks: int) -> bytes:
    """`data` with its sound track's one edit starting `ticks` into the media, as an encoder delay does.

    An AAC encoder primes its first frame, and ffmpeg's muxer says so with an edit whose `media_time`
    skips it: the sample heard at 0 is the one `ticks` into the track, so its timestamp on the media's
    own clock is that much later than where it is heard. The edit is shortened by the same time so it
    still ends where the media does. Only the edit's two fields change, so nothing else moves.
    """
    edited = bytearray(data)
    moov, trak, mdia = _sound_track_path(edited)[:3]
    elst = _child(edited, _child(edited, trak, b"edts"), b"elst")
    assert edited[elst + 8] == 0 and struct.unpack_from(">I", edited, elst + 12)[0] == 1, "one version-0 edit"
    # mvhd and mdhd, version 0: header, version and flags, two times, then the timescale.
    movie_timescale = struct.unpack_from(">I", edited, _child(edited, moov, b"mvhd") + 20)[0]
    track_timescale = struct.unpack_from(">I", edited, _child(edited, mdia, b"mdhd") + 20)[0]
    duration, media_time = struct.unpack_from(">Ii", edited, elst + 16)
    assert media_time == 0, "the edit starts at the head of the media"
    struct.pack_into(">Ii", edited, elst + 16, duration - ticks * movie_timescale // track_timescale, ticks)
    return bytes(edited)


def truncated_in_audio(data: bytes, packets: int) -> bytes:
    """`data` cut off after its sound track's first `packets` packets, as an interrupted download is.

    The tables still declare every packet, so the track's segment runs to its declared end while the
    bytes run out. The cut is at the end of a packet, so no packet is half there.
    """
    stbl = _sound_track_path(data)[4]
    sizes_box, chunks_box, runs_box = (_child(data, stbl, kind) for kind in (b"stsz", b"stco", b"stsc"))
    assert struct.unpack_from(">I", data, sizes_box + 12)[0] == 0, "one size per packet"
    count = struct.unpack_from(">I", data, sizes_box + 16)[0]
    sizes = struct.unpack_from(f">{count}I", data, sizes_box + 20)
    chunk_count = struct.unpack_from(">I", data, chunks_box + 12)[0]
    chunks = struct.unpack_from(f">{chunk_count}I", data, chunks_box + 16)
    runs = [
        struct.unpack_from(">III", data, runs_box + 16 + 12 * index)
        for index in range(struct.unpack_from(">I", data, runs_box + 12)[0])
    ]
    ends: list[int] = []
    for chunk, offset in enumerate(chunks, start=1):
        per_chunk = [packets_in_chunk for first, packets_in_chunk, _ in runs if first <= chunk][-1]
        for _ in range(per_chunk):
            if len(ends) < count:
                offset += sizes[len(ends)]
                ends.append(offset)
    assert 0 < packets < count, f"the sound track has {count} packets"
    return data[: ends[packets - 1]]
