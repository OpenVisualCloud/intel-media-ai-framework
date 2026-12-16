# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The demuxer link decision, proved without a demuxer.

`requested_stream_absent` is what separates a `NO_*_STREAM` report from a `MEDIA_CORRUPT` one, and
until this file existed its only coverage was the container fault layer — the most expensive layer in
the repository, for a predicate that is pure arithmetic over a pad count. The cases that matter are
the two that look identical from the outside: a container that parsed but has no stream at the
requested index, and a container too damaged to expose a matching pad at all.
"""

# `== []` is kept over `not ...`: it also pins the type, so a stub that records into a tuple or a
# generator cannot pass as empty, and pytest prints the unexpected entries on failure.
# pylint: disable=use-implicit-booleaness-not-comparison

from types import SimpleNamespace

from media_mcp.pipelines.gst_support import DemuxStreamLinker

VIDEO = "video/x-h264"
AUDIO = "audio/mpeg"


class FakeGst:
    class PadLinkReturn:
        OK = "ok"
        REFUSED = "refused"


class FakeCaps:
    def __init__(self, name: str | None) -> None:
        self._name = name

    def get_size(self) -> int:
        return 0 if self._name is None else 1

    def get_structure(self, _index):
        return SimpleNamespace(get_name=lambda: self._name)


class FakePad:
    """A demuxer source pad. `negotiated` chooses which of the two caps queries answers."""

    def __init__(
        self,
        caps_name: str | None,
        link_result: str = FakeGst.PadLinkReturn.OK,
        negotiated: bool = True,
    ) -> None:
        self._caps = FakeCaps(caps_name)
        self._link_result = link_result
        self._negotiated = negotiated
        self.linked_to: list[object] = []

    def get_current_caps(self):
        return self._caps if self._negotiated else None

    def query_caps(self, _filter):
        return self._caps

    def link(self, peer):
        self.linked_to.append(peer)
        return self._link_result


class RecordingDownstream:
    """The conversion chain's sink pad. Records that it was asked for, so a test can prove it
    was *not* asked for — the observation that separates "declined to link" from "linked"."""

    def __init__(self) -> None:
        self.requests = 0
        self.pad = object()

    def __call__(self):
        self.requests += 1
        return self.pad


def build(stream_index: int, downstream: RecordingDownstream, media_prefix: str = "video/"):
    return DemuxStreamLinker(
        gst=FakeGst,
        media_prefix=media_prefix,
        stream_index=stream_index,
        downstream_pad=downstream,
    )


def test_requested_index_links_and_is_not_reported_absent() -> None:
    downstream = RecordingDownstream()
    linker = build(0, downstream)
    pad = FakePad(VIDEO)

    linker.link(None, pad)

    assert pad.linked_to == [downstream.pad]
    assert linker.matched_pad_count == 1
    assert not linker.requested_stream_absent


def test_a_matched_pad_below_the_requested_index_is_positive_evidence_of_absence() -> None:
    """One video stream, index 1 requested: the container parsed and does not have it."""
    downstream = RecordingDownstream()
    linker = build(1, downstream)
    pad = FakePad(VIDEO)

    linker.link(None, pad)

    assert linker.requested_stream_absent
    # Nothing was linked, and the chain was never even asked for its pad.
    assert pad.linked_to == []
    assert downstream.requests == 0


def test_no_matching_pad_at_all_is_not_reported_absent() -> None:
    """The corrupt-media shape, and the one a `not linked` predicate gets wrong.

    A header truncation errors out of the demuxer with no matching pad ever appearing. Nothing
    linked here either, so any predicate resting on "did we link" would call this a missing stream
    and hide the damage behind a non-retryable `NO_VIDEO_STREAM`.
    """
    downstream = RecordingDownstream()
    linker = build(0, downstream)

    linker.link(None, FakePad(AUDIO))
    linker.link(None, FakePad(None))

    assert linker.matched_pad_count == 0
    assert not linker.requested_stream_absent
    assert downstream.requests == 0


def test_a_later_pad_of_the_same_type_neither_relinks_nor_flips_the_verdict() -> None:
    downstream = RecordingDownstream()
    linker = build(0, downstream)
    requested = FakePad(VIDEO)
    extra = FakePad(VIDEO)

    linker.link(None, requested)
    linker.link(None, extra)

    assert requested.linked_to == [downstream.pad]
    assert extra.linked_to == []
    assert linker.matched_pad_count == 2
    assert not linker.requested_stream_absent


def test_an_unnegotiated_pad_is_matched_through_its_query_caps() -> None:
    """A demuxer pad often has no current caps at signal time; the query is the fallback."""
    downstream = RecordingDownstream()
    linker = build(0, downstream)
    pad = FakePad(VIDEO, negotiated=False)

    linker.link(None, pad)

    assert pad.linked_to == [downstream.pad]


def test_a_refused_link_stays_a_corrupt_report_rather_than_a_missing_stream() -> None:
    """The pad matched at the requested index, so the stream is present and absence is false.

    A refused link leaves no data flowing, which the bounded state wait surfaces as a startup
    failure — the honest outcome, since a refusal says nothing about the stream being missing.
    """
    downstream = RecordingDownstream()
    linker = build(0, downstream)
    pad = FakePad(VIDEO, link_result=FakeGst.PadLinkReturn.REFUSED)

    linker.link(None, pad)

    assert pad.linked_to == [downstream.pad]
    assert not linker.requested_stream_absent
