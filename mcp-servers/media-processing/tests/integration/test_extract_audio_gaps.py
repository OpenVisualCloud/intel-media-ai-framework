# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# pylint: disable=duplicate-code  # each tool's tests keep their own fixtures, so sibling tools' modules share scaffolding
"""A gap in the audio timestamps must never make `extract_audio` return less audio and call it a success.

Found on YouTube downloads merged by yt-dlp. WebM's whole-millisecond timestamps leave the first Opus
packet 1 ms long, and converting to AAC keeps that as a 1 072-tick packet. ffmpeg and GStreamer play
those files in full, but `extract_audio` returned only the first 30 s piece, with `status: ok` and no
warning. A 1 ms gap inside a piece made that piece measure 2 ms short, and a short piece was read as
the end of the audio.

The test asks a metamorphic question, so it pins no number from the fixture. The same request is made
over the committed clip and over a copy of it with a gap inserted. Inserting a gap of g ns may lose at
most g ns of coverage (a gap holds no audio), plus one output sample per piece boundary. A real
truncation loses at least the rest of a piece, so the tolerance never hides one.

The cases are chosen to break one assumption each, not to replay the report:
- where the gap sits: after the first packet (the downloaded shape), deep inside the first piece,
  inside a later piece;
- how big it is: one 16 kHz output sample, 1 ms, 20 ms (all small enough for the resampler to absorb);
- where the range starts, and whether pieces overlap, because the first report showed the outcome
  changing with the start.

A gap too large to absorb is held only to the weaker rule: it may be refused as `UNSUPPORTED_MEDIA`,
but if it is published, it is published whole.
"""

import shutil
import subprocess
import wave
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from mcp import Client
from tests.integration.mp4_timing import (
    truncated_in_audio,
    with_audio_durations,
    with_audio_gap,
    with_audio_media_time,
    with_audio_timestamps_rounded,
)

from media_mcp.artifacts.workspace import WorkspaceArtifactStore
from media_mcp.contracts.audio import ExtractAudioResult
from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity
from media_mcp.idempotency.memory import InMemoryIdempotencyRepository
from media_mcp.mcp.server import PROTOCOL_VERSION, MediaAdapters, create_server
from media_mcp.pipelines.gst_audio import GstAudioExtractor
from media_mcp.pipelines.gst_discover import GstPbutilsMediaDiscoverer
from media_mcp.sources.workspace import WorkspaceSourceResolver

pytestmark = [pytest.mark.integration, pytest.mark.anyio]

FIXTURE = Path(__file__).parents[1] / "media" / "h264-aac-2s.mp4"
SECOND = 1_000_000_000
NS_PER_OUTPUT_SAMPLE = 62_500
TICKS_PER_SECOND = 48_000  # the fixture's audio timescale
#: The fixture's declared duration, rounded down to the millisecond so the range stays inside it.
RANGE_END_NS = 2_021_000_000

#: (packet the gap follows, its length in ticks). 48 ticks is 1 ms; 3 ticks is one output sample.
ABSORBED_GAPS = [
    pytest.param(1, 48, id="1ms-after-the-first-packet"),
    pytest.param(1, 3, id="one-output-sample"),
    pytest.param(30, 48, id="1ms-inside-the-first-piece"),
    pytest.param(60, 48, id="1ms-inside-the-second-piece"),
    pytest.param(1, 960, id="20ms"),
]
#: (range start, piece duration, overlap).
REQUESTS = [
    pytest.param(0, SECOND, 0, id="from-0"),
    pytest.param(50_000_000, SECOND, 0, id="from-50ms"),
    pytest.param(0, SECOND, SECOND // 2, id="overlapping"),
]


async def _extract_in(
    directory: Path, source: bytes, start_ns: int, piece_ns: int | None, overlap_ns: int, end_ns: int = RANGE_END_NS
) -> tuple[ExtractAudioResult, Path]:
    """One `extract_audio` call over `source`, through the server, in a workspace of its own."""
    workspace_root = directory / "workspace"
    (workspace_root / "inputs").mkdir(parents=True)
    (workspace_root / "inputs" / "clip.mp4").write_bytes(source)
    context = LocalExecutionContextProvider().provision(
        VerifiedIdentity(principal_id="developer", tenant_id="local"), workspace_root
    )
    server = create_server(
        execution_context=context,
        source_resolver=WorkspaceSourceResolver(max_source_bytes=2 * 1024 * 1024),
        media_discoverer=GstPbutilsMediaDiscoverer(),
        artifact_store=WorkspaceArtifactStore(),
        idempotency_repository=InMemoryIdempotencyRepository(),
        media_adapters=MediaAdapters(audio_extractor=GstAudioExtractor()),
    )
    async with Client(server, mode=PROTOCOL_VERSION) as client:
        response = await client.call_tool(
            "extract_audio",
            {
                "workspace_id": context.workspace_handle.workspace_id,
                "idempotency_key": "gap",
                "source": {"uri": "workspace://inputs/clip.mp4", "expected_sha256": sha256(source).hexdigest()},
                "options": {
                    "source_range": {"time_domain": "source", "start_ns": start_ns, "end_ns": end_ns},
                    "stream_index": 0,
                    **({} if piece_ns is None else {"piece_duration_ns": piece_ns, "overlap_ns": overlap_ns}),
                },
                "execution": {"timeout_seconds": 30},
            },
        )
    return ExtractAudioResult.model_validate(response.structured_content), workspace_root


async def _extract(directory: Path, source: bytes, start_ns: int, piece_ns: int, overlap_ns: int):
    return (await _extract_in(directory, source, start_ns, piece_ns, overlap_ns))[0]


def _spans(result: ExtractAudioResult) -> list[tuple[int, int]]:
    return [(artifact.source_range.start_ns, artifact.source_range.end_ns) for artifact in result.artifacts]


def _uncovered_ns(spans: list[tuple[int, int]], start_ns: int, end_ns: int) -> int:
    """How much of `[start_ns, end_ns)` no span covers."""
    covered, cursor = 0, start_ns
    for span_start, span_end in sorted(spans):
        span_start, span_end = max(span_start, cursor), min(span_end, end_ns)
        if span_end > span_start:
            covered += span_end - span_start
            cursor = span_end
    return (end_ns - start_ns) - covered


async def _reference(tmp_path: Path, start_ns: int, piece_ns: int, overlap_ns: int) -> int:
    """How much of the range the same request leaves uncovered on the committed clip, without a gap."""
    reference = await _extract(tmp_path / "reference", FIXTURE.read_bytes(), start_ns, piece_ns, overlap_ns)
    assert reference.status == "ok", reference.error
    return _uncovered_ns(_spans(reference), start_ns, RANGE_END_NS)


@pytest.mark.parametrize(("start_ns", "piece_ns", "overlap_ns"), REQUESTS)
@pytest.mark.parametrize(("packet", "ticks"), ABSORBED_GAPS)
async def test_a_small_gap_costs_at_most_its_own_length_of_audio(
    tmp_path, packet, ticks, start_ns, piece_ns, overlap_ns
) -> None:
    baseline_uncovered_ns = await _reference(tmp_path, start_ns, piece_ns, overlap_ns)
    gapped = with_audio_gap(FIXTURE.read_bytes(), packet, ticks)

    result = await _extract(tmp_path / "gapped", gapped, start_ns, piece_ns, overlap_ns)

    assert result.status == "ok", result.error
    spans = _spans(result)
    gap_ns = ticks * SECOND // TICKS_PER_SECOND
    allowed_ns = baseline_uncovered_ns + gap_ns + len(spans) * NS_PER_OUTPUT_SAMPLE
    uncovered_ns = _uncovered_ns(spans, start_ns, RANGE_END_NS)
    assert uncovered_ns <= allowed_ns, (
        f"a {gap_ns} ns gap left {uncovered_ns} ns of the range without audio, at most {allowed_ns} "
        f"was allowed; pieces returned: {spans}"
    )


@pytest.mark.parametrize(("start_ns", "piece_ns", "overlap_ns"), REQUESTS)
async def test_a_large_gap_is_published_as_silence_and_reported(tmp_path, start_ns, piece_ns, overlap_ns) -> None:
    """A gap no rounding explains is audio the source does not have: silence, said out loud.

    A gap of 50 ms is far past any timestamp jitter. The piece still covers its span, because the
    timeline is what transcripts are placed on, and the result says that silence was put there.
    """
    baseline_uncovered_ns = await _reference(tmp_path, start_ns, piece_ns, overlap_ns)
    gap_ticks = 2_400  # 50 ms
    gapped = with_audio_gap(FIXTURE.read_bytes(), 30, gap_ticks)

    result = await _extract(tmp_path / "gapped", gapped, start_ns, piece_ns, overlap_ns)

    assert result.status == "ok", result.error
    spans = _spans(result)
    allowed_ns = baseline_uncovered_ns + gap_ticks * SECOND // TICKS_PER_SECOND + len(spans) * NS_PER_OUTPUT_SAMPLE
    assert _uncovered_ns(spans, start_ns, RANGE_END_NS) <= allowed_ns, f"published short: {spans}"
    assert any("silence" in warning for warning in result.warnings), result.warnings


# --- Where the audio lands, and what it sounds like -----------------------------------------------------
#
# Coverage alone passes an extraction that keeps every sample but puts it in the wrong place, or splices
# the signal. These cases listen to the audio. The source is a click every 100 ms, generated here, so a
# click's onset is a point on the timeline that can be found in any piece. What is compared is the
# changed file's onsets against the clean file's, so the encoder's own delay cancels out.

TICK_CLIP_END_NS = 3_000_000_000
TICK_INTERVAL_NS = 100_000_000
#: How far a click may land from where the video has it. Far below anything audible as a lip-sync
#: error, and far above the sample grid; a gap moved into the next piece, or absorbed, misses it.
PLACEMENT_TOLERANCE_NS = 2_000_000
#: Onsets this close to a piece's start or a changed packet boundary are not judged: a piece can open
#: inside a click, and an onset straddling the boundary has no single expected time.
_ONSET_MARGIN_NS = 10_000_000


def _ticks_clip(path: Path, *, audio_offset_ns: int = 0, audio_ns: int = TICK_CLIP_END_NS) -> bytes:
    """Three seconds of H.264 video and AAC clicks every 100 ms, encoded like the committed fixtures.

    `audio_offset_ns` starts the audio that late, which `mp4mux` writes as an empty edit before the
    track's media, and `audio_ns` is how long the audio lasts.
    """
    launcher = shutil.which("gst-launch-1.0")
    assert launcher is not None, "the pinned image provides gst-launch-1.0"
    graph = (
        f"mp4mux name=mux faststart=true ! filesink location={path} "
        "videotestsrc num-buffers=90 ! video/x-raw,width=320,height=240,framerate=30/1 ! videoconvert "
        "! video/x-raw,format=I420 ! openh264enc ! h264parse ! queue ! mux.video_0 "
        f"audiotestsrc wave=ticks tick-interval={TICK_INTERVAL_NS} timestamp-offset={audio_offset_ns} "
        f"num-buffers={audio_ns * 48 // 1_000_000_000} samplesperbuffer=1000 "
        "! audio/x-raw,format=F32LE,rate=48000,channels=2 ! avenc_aac bitrate=128000 ! aacparse ! queue ! mux.audio_0"
    )
    completed = subprocess.run(
        [launcher, "-q", *graph.split()], capture_output=True, text=True, timeout=60, check=False
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    return path.read_bytes()


def _pieces(result: ExtractAudioResult, workspace_root: Path) -> list[tuple[int, np.ndarray]]:
    """Each published piece as (source start ns, 16 kHz samples)."""
    pieces = []
    for artifact in result.artifacts:
        path = workspace_root / "artifacts" / artifact.uri.removeprefix("workspace://artifacts/")
        with wave.open(str(path)) as reader:
            samples = np.frombuffer(reader.readframes(reader.getnframes()), dtype=np.int16).astype(np.float64)
        pieces.append((artifact.source_range.start_ns, samples))
    return pieces


def _onsets_ns(pieces: list[tuple[int, np.ndarray]]) -> list[int]:
    """Source times of every click onset: a loud sample after 10 ms of quiet, away from a piece's start."""
    onsets: set[int] = set()
    for start_ns, samples in pieces:
        loud = np.abs(samples) > 0.2 * np.abs(samples).max()
        quiet = 160  # 10 ms at 16 kHz
        for index in np.flatnonzero(loud):
            if index * NS_PER_OUTPUT_SAMPLE >= _ONSET_MARGIN_NS and not loud[index - quiet : index].any():
                onsets.add(start_ns + int(index) * NS_PER_OUTPUT_SAMPLE)
    return sorted(onsets)


#: (packet the gap follows, its length in ticks): one too short to matter for placement, one that must be
#: filled, each inside a different piece of a 1 s tiling.
PLACED_GAPS = [
    pytest.param(30, 48, id="1ms-in-the-first-piece"),
    pytest.param(62, 960, id="20ms-in-the-second-piece"),
    pytest.param(30, 2_400, id="50ms-in-the-first-piece"),
    # Packet 45 ends at 0.981 s, so this gap runs across the 1 s boundary into the second piece.
    pytest.param(45, 2_400, id="50ms-across-a-piece-start"),
]


@pytest.mark.parametrize("piece_ns", [pytest.param(None, id="one-piece"), pytest.param(SECOND, id="1s-pieces")])
@pytest.mark.parametrize(("packet", "ticks"), PLACED_GAPS)
async def test_audio_after_a_gap_is_heard_where_the_video_has_it(tmp_path, packet, ticks, piece_ns) -> None:
    clean = _ticks_clip(tmp_path / "ticks.mp4")
    reference = _onsets_ns(_pieces(*await _extract_in(tmp_path / "clean", clean, 0, None, 0, TICK_CLIP_END_NS)))
    assert len(reference) >= 25, f"the click track did not come through: {reference}"
    gap_ns = ticks * SECOND // TICKS_PER_SECOND
    # The packet boundary the gap follows, on the clean timeline: every click after it moves by the gap.
    boundary_ns = (packet + 1) * 1024 * SECOND // TICKS_PER_SECOND
    expected = [
        onset + (gap_ns if onset >= boundary_ns else 0)
        for onset in reference
        if abs(onset - boundary_ns) > _ONSET_MARGIN_NS and onset + gap_ns < TICK_CLIP_END_NS - _ONSET_MARGIN_NS
    ]

    result, workspace_root = await _extract_in(
        tmp_path / "gapped", with_audio_gap(clean, packet, ticks), 0, piece_ns, 0, TICK_CLIP_END_NS
    )

    assert result.status == "ok", result.error
    heard = _onsets_ns(_pieces(result, workspace_root))
    starts = [artifact.source_range.start_ns for artifact in result.artifacts]
    judged = [onset for onset in expected if not any(0 <= onset - start < _ONSET_MARGIN_NS for start in starts)]
    misplaced = [onset for onset in judged if not any(abs(onset - got) <= PLACEMENT_TOLERANCE_NS for got in heard)]
    assert not misplaced, f"clicks expected at {misplaced} ns were not heard within 2 ms; heard {heard}"


@pytest.mark.parametrize("piece_ns", [pytest.param(None, id="one-piece"), pytest.param(SECOND, id="1s-pieces")])
async def test_timestamps_rounded_to_the_millisecond_change_no_sample(tmp_path, piece_ns) -> None:
    """Jitter is not a gap: a coarse clock moves packets by under half a millisecond, both ways.

    Rounding every timestamp to a whole millisecond (as WebM does) leaves the decoded samples exactly as
    they were, so the extracted audio must be the clean file's (`_changed_window_share` says what "the
    same" means across a seek). Splicing silence in and samples out at every packet is how a gap filler that takes
    jitter for gaps damages it, and that changes almost every 20 ms of the signal. Nothing is reported,
    because nothing was missing.
    """
    clean = _ticks_clip(tmp_path / "ticks.mp4")
    reference, _ = await _extract_in(tmp_path / "clean", clean, 0, piece_ns, 0, TICK_CLIP_END_NS)
    jittered = with_audio_timestamps_rounded(clean, 48)

    result, workspace_root = await _extract_in(tmp_path / "jittered", jittered, 0, piece_ns, 0, TICK_CLIP_END_NS)

    assert result.status == "ok", result.error
    assert result.warnings == []
    assert len(result.artifacts) == len(reference.artifacts)
    reference_pieces = _pieces(reference, tmp_path / "clean" / "workspace")
    for (_, got), (_, want) in zip(_pieces(result, workspace_root), reference_pieces, strict=True):
        assert _changed_window_share(got, want) < 0.02, "the jittered extraction was spliced"


def _changed_window_share(got: np.ndarray, want: np.ndarray) -> float:
    """The share of 20 ms windows carrying signal that no shift of up to 1 ms makes `want` again.

    "Makes `want`" is a normalised correlation of at least 0.98, not sample equality. A piece seeked
    into a file with rounded timestamps starts where the file's own timestamp puts the cut, a third of a
    millisecond from the clean file's (measured: 16 of 48 000 ticks at 1 s, since 1024 mod 48 = 16), and
    that is not a whole number of 16 kHz samples. So the resampler sees the same signal at another phase,
    and the samples differ by far more than rounding while the audio is the same. Splicing a sample in or
    out at every packet breaks the correlation in about a third of the windows; a correct extraction
    breaks it in none.
    """
    window, reach = 320, 16
    changed = total = 0
    for start in range(reach, min(len(got), len(want)) - window - reach, window):
        segment = got[start : start + window]
        if np.abs(segment).max() < 100:
            continue
        total += 1
        best = max(
            float(np.dot(segment, other) / (np.linalg.norm(segment) * np.linalg.norm(other) + 1e-9))
            for other in (want[start + shift : start + shift + window] for shift in range(-reach, reach + 1))
        )
        changed += best < 0.98
    return changed / max(total, 1)


# --- Where a track's audio is heard, against how its samples are stamped ---------------------------------
#
# An edit list moves a track's samples on the media's own clock away from where they are heard, and a
# demuxer reports that in the segment rather than in the timestamps. These cases move the clicks with
# an edit and check every piece's labels against where the clicks are heard: the clean clip's onsets,
# moved by the edit, must be heard within `PLACEMENT_TOLERANCE_NS`, and nothing else may be.

#: One encoder-delay frame: 1024 samples of the 48 kHz track, in its own ticks and in time.
_PRIMING_TICKS = 1024
_PRIMING_NS = _PRIMING_TICKS * SECOND // TICKS_PER_SECOND
#: (piece duration, overlap) for one request, abutting pieces, and overlapping ones.
PIECINGS = [
    pytest.param(None, 0, id="one-piece"),
    pytest.param(SECOND, 0, id="1s-pieces"),
    pytest.param(SECOND, SECOND // 2, id="overlapping-1s-pieces"),
]


def _heard_where_expected(result: ExtractAudioResult, workspace_root: Path, expected: list[int]) -> None:
    """Every expected click heard within the tolerance, and no click heard anywhere unexpected."""
    heard = _onsets_ns(_pieces(result, workspace_root))
    starts = [artifact.source_range.start_ns for artifact in result.artifacts]
    judged = [onset for onset in expected if not any(0 <= onset - start < _ONSET_MARGIN_NS for start in starts)]
    assert len(judged) >= 5, f"too few clicks to judge: {judged}"
    misplaced = [onset for onset in judged if not any(abs(onset - got) <= PLACEMENT_TOLERANCE_NS for got in heard)]
    assert not misplaced, f"clicks expected at {misplaced} ns were not heard within 2 ms; heard {heard}"
    # Only between the first and last click the reference places: past them it holds no clicks to compare.
    window = (min(expected) - TICK_INTERVAL_NS // 2, max(expected) + TICK_INTERVAL_NS // 2)
    unexpected = [
        got
        for got in heard
        if window[0] <= got <= window[1] and not any(abs(onset - got) <= PLACEMENT_TOLERANCE_NS for onset in expected)
    ]
    assert not unexpected, f"clicks were heard at {unexpected} ns, where the source has none; expected {expected}"


async def _reference_onsets(tmp_path: Path) -> list[int]:
    clean = _ticks_clip(tmp_path / "ticks.mp4")
    reference = _onsets_ns(_pieces(*await _extract_in(tmp_path / "clean", clean, 0, None, 0, TICK_CLIP_END_NS)))
    assert len(reference) >= 25, f"the click track did not come through: {reference}"
    return reference


@pytest.mark.parametrize(("piece_ns", "overlap_ns"), PIECINGS)
async def test_an_encoder_delay_edit_list_is_heard_where_its_edit_places_it(tmp_path, piece_ns, overlap_ns) -> None:
    """The sample heard at 0 is the one a frame into the track, and the pieces say it is heard at 0.

    Read from the buffers' own clock, every piece of such a source was labelled one frame late — the
    case the admitted basketball footage showed — and the clicks were placed that far off the video.
    """
    reference = await _reference_onsets(tmp_path)
    delayed = with_audio_media_time(_ticks_clip(tmp_path / "ticks.mp4"), _PRIMING_TICKS)

    result, workspace_root = await _extract_in(tmp_path / "delayed", delayed, 0, piece_ns, overlap_ns, TICK_CLIP_END_NS)

    assert result.status == "ok", result.error
    assert result.artifacts[0].source_range.start_ns == 0
    expected = [onset - _PRIMING_NS for onset in reference if onset - _PRIMING_NS >= _ONSET_MARGIN_NS]
    _heard_where_expected(result, workspace_root, expected)


@pytest.mark.parametrize("offset_ns", [pytest.param(SECOND // 2, id="inside"), pytest.param(1_250_000_000, id="past")])
@pytest.mark.parametrize(("piece_ns", "overlap_ns"), PIECINGS)
async def test_a_track_behind_an_empty_edit_is_heard_where_it_starts(tmp_path, piece_ns, overlap_ns, offset_ns) -> None:
    """Audio that starts late is labelled from where it starts, however the range is cut.

    The track's first sample is stamped 0 on its own clock. Read from that clock, a set over a clip
    whose audio starts half a second in published half a second of the track, labelled half a second
    early, with `ok`. Starting past the first one-second span leaves that span with no audio at all.
    """
    reference = await _reference_onsets(tmp_path)
    late = _ticks_clip(tmp_path / "late.mp4", audio_offset_ns=offset_ns, audio_ns=TICK_CLIP_END_NS - offset_ns)

    result, workspace_root = await _extract_in(tmp_path / "late", late, 0, piece_ns, overlap_ns, TICK_CLIP_END_NS)

    assert result.status == "ok", result.error
    assert result.artifacts[0].source_range.start_ns == offset_ns
    assert result.artifacts[-1].source_range.end_ns >= TICK_CLIP_END_NS - _ONSET_MARGIN_NS
    expected = [onset + offset_ns for onset in reference if onset + offset_ns < TICK_CLIP_END_NS - _ONSET_MARGIN_NS]
    _heard_where_expected(result, workspace_root, expected)


@pytest.mark.parametrize(("piece_ns", "overlap_ns"), PIECINGS)
async def test_audio_ending_inside_a_span_ends_the_set_there(tmp_path, piece_ns, overlap_ns) -> None:
    """A track shorter than its video is published to its own end, and the set stops with it."""
    reference = await _reference_onsets(tmp_path)
    audio_ns = 2_187_500_000
    short = _ticks_clip(tmp_path / "short.mp4", audio_ns=audio_ns)

    result, workspace_root = await _extract_in(tmp_path / "short", short, 0, piece_ns, overlap_ns, TICK_CLIP_END_NS)

    assert result.status == "ok", result.error
    assert result.warnings == []
    end_ns = result.artifacts[-1].source_range.end_ns
    # The encoder's priming frame comes first and its last frame is rounded up, and nothing further.
    assert audio_ns <= end_ns <= audio_ns + 2 * _PRIMING_NS + NS_PER_OUTPUT_SAMPLE, end_ns
    _heard_where_expected(result, workspace_root, [onset for onset in reference if onset < audio_ns])


@pytest.mark.parametrize(("piece_ns", "overlap_ns"), PIECINGS)
async def test_a_stream_cut_off_inside_its_media_ends_where_its_audio_does(tmp_path, piece_ns, overlap_ns) -> None:
    """A file cut off mid-download: the tables declare three seconds, the bytes hold far less.

    `audiorate` fills each run that reaches the cut to its stop, so the pieces measured whole and the
    first span past the cut failed the request as a missing stream. The set now ends where the sound
    does: no silence reported as a gap, and the last piece still has clicks in its last tenth of a
    second rather than a tail of fill.
    """
    reference = await _reference_onsets(tmp_path)
    packets = 70
    cut = truncated_in_audio(_ticks_clip(tmp_path / "ticks.mp4"), packets)
    declared_ns = packets * 1024 * SECOND // TICKS_PER_SECOND

    result, workspace_root = await _extract_in(tmp_path / "cut", cut, 0, piece_ns, overlap_ns, TICK_CLIP_END_NS)

    assert result.status == "ok", result.error
    assert result.warnings == []
    end_ns = result.artifacts[-1].source_range.end_ns
    # The demuxer stops at the first packet of either track it cannot read, which can be video's.
    assert SECOND // 2 < end_ns <= declared_ns + NS_PER_OUTPUT_SAMPLE, end_ns
    last_start_ns, last = _pieces(result, workspace_root)[-1]
    tail = last[-(TICK_INTERVAL_NS // NS_PER_OUTPUT_SAMPLE) :]
    assert np.abs(tail).max() > 0.2 * np.abs(last).max(), "the last piece ends in silence the source does not have"
    assert last_start_ns + len(last) * NS_PER_OUTPUT_SAMPLE == end_ns
    _heard_where_expected(result, workspace_root, [onset for onset in reference if onset < end_ns - _ONSET_MARGIN_NS])


async def test_a_gap_longer_than_a_piece_is_refused_not_taken_for_the_end(tmp_path) -> None:
    """A whole piece without audio, with audio after it, cannot be placed, and must not end the set.

    1.5 s of the click track's timestamps are missing after 0.64 s, so the second 1 s span holds no
    audio at all. Taking it for the end of the audio would return `ok` with everything after the gap
    missing; the request is refused instead, saying why.
    """
    clean = _ticks_clip(tmp_path / "ticks.mp4")
    gapped = with_audio_gap(clean, 29, 72_000)

    result, _ = await _extract_in(tmp_path / "gapped", gapped, 0, SECOND, 0, TICK_CLIP_END_NS)

    assert result.status == "error"
    assert result.error is not None and result.error.code == "UNSUPPORTED_MEDIA", result.error
    assert "gap longer than a piece" in result.error.message


@pytest.mark.parametrize("piece_ns", [pytest.param(None, id="one-piece"), pytest.param(SECOND, id="1s-pieces")])
async def test_audio_dropped_where_timestamps_overlap_is_reported(tmp_path, piece_ns) -> None:
    """Timestamps that step back put two packets over the same instant; one of them cannot be kept.

    Packet 30 of the committed fixture is stamped 200 ticks (about 4 ms) shorter than its samples, so
    the next packet overlaps it by more than the gap tolerance and `audiorate` drops the overlap. That
    is source audio left out, and the result says so, as it says when it inserts silence.
    """

    def shortened(durations: list[int]) -> list[int]:
        durations[30] -= 200
        return durations

    overlapping = with_audio_durations(FIXTURE.read_bytes(), shortened)

    result, _ = await _extract_in(tmp_path / "overlap", overlapping, 0, piece_ns, 0)

    assert result.status == "ok", result.error
    assert any("overlap" in warning for warning in result.warnings), result.warnings
