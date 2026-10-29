"""One graph skeleton for the operations that decode a stream out of a container.

The adapters here were each carrying their own copy of the same sequence: declare elements and
static links, link the demuxer's and the decoder's dynamic pads as they appear, reach a running
state through an optional seek, take output while polling the bus, then tear down to NULL and
prove it was reached. Only the taking of output is per-operation. This module owns the rest, so
a state-wait or teardown fix lands once instead of once per tool — which is the failure this
extraction exists to prevent, since those are the parts where the subtle faults live.

**Every demuxing adapter in this repository now runs through here**, which is what makes that
"lands once" claim true rather than aspirational: while any adapter kept its own copy of the
sequence, the same fix still had to be written more than once, and for two releases it did.

What stays with the operation is `GraphOperation`: its element properties, its pad probes, its
seek, what it does with each unit of output, **and what ending means to it**. That last one is
not the skeleton's to assume. An operation may declare itself complete while the source still
has more to give, it names the outcome that completion publishes, and running out of source is
a failure for an operation that was searching for one frame. The element graph itself stays
pinned per operation and is asserted as lineage, so `GraphSpec` is a value the operation
supplies rather than anything this module decides.

Native bindings arrive as the `gst` parameter and are never imported at module scope, so the fast
test layers keep running on a bare host.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from media_mcp.pipelines.gst_support import (
    DemuxStreamLinker,
    RawStreamLinker,
    StateWaitDiagnostics,
    raise_on_cancellation,
    wait_for_state,
)
from media_mcp.pipelines.lifecycle import GstPipelineLifecycle

# Both of these read the same for every operation that opens a file through a demuxer: the pad
# that failed to link is the container's, and an error on the bus at that point is the media's.
_SOURCE_LINK_MESSAGE = "The media cannot be linked."
_PIPELINE_FAILED_MESSAGE = "The media pipeline failed."
# The runner names these itself: the container boundary it links and reports separately from a
# failure in the operation's own chain. A decoder is named by the operation instead, or not at all.
# `demux` is required only of a graph that opens a container — see `GraphSpec.source_downstream`.
_REQUIRED_ALIASES = frozenset({"source"})
_CONTAINER_ALIASES = frozenset({"demux"})


class StreamGate(Protocol):
    """What the state wait needs from whatever linked the source: did the stream ever appear.

    A demuxing graph answers from its linker. A graph with no container answers "yes, always": its
    one stream is linked statically before the pipeline starts, so "the requested stream never
    appeared" is not a state it can be in, and reporting a missing stream there would be inventing a
    failure that cannot happen.
    """

    @property
    def requested_stream_absent(self) -> bool: ...


@dataclass(frozen=True)
class _StaticSourceGate:
    """The gate for a graph whose source links straight into its chain."""

    @property
    def requested_stream_absent(self) -> bool:
        return False


@dataclass(frozen=True)
class DecodedBranch:
    """The decoder whose dynamic pads carry raw media, and where they link.

    Optional, and the option is the point: a remux copies compressed data straight through and
    **decodes nothing**, which is what makes it fast and lossless. A graph without one links a
    single dynamic pad rather than two.
    """

    decoder: str
    media_prefix: str
    downstream: str


@dataclass(frozen=True)
class GraphSpec:
    """One operation's pinned element graph, as data.

    The aliases `source` and `demux` are required: the runner links them as the container boundary
    and reports a failure there differently from one in the operation's own chain. `decoded` is
    optional, because a remux decodes nothing. `static_links` names every neighbouring pair the
    runner links directly — that is, every pair except the one or two the demuxer and any decoder
    link as their pads appear.

    **Every alias is checked here, at construction.** It is the only place a mistyped one can be
    reported usefully: the two downstream aliases are resolved inside a `pad-added` handler on the
    streaming thread, where PyGObject prints the `KeyError` and swallows it, so the link silently
    never happens and the operation reports a startup or missing-stream failure instead of the
    coding error it actually is.
    """

    name: str
    elements: tuple[tuple[str, str], ...]
    static_links: tuple[tuple[str, str], ...]
    demux_media_prefix: str | None = None
    demux_downstream: str | None = None
    decoded: DecodedBranch | None = None
    #: Where `source` links when the graph opens **no container at all**, which is the still-image
    #: case: one stream, known before the pipeline is built, so there is no pad to wait for and no
    #: stream index to select. Exactly one of this and `demux_downstream` is set.
    source_downstream: str | None = None
    #: The element whose sink pad carries a key-unit seek's gate (`SeekGate`), when the expensive
    #: stage is not the first one after the decoder. Left unset, the gate sits where decoded frames
    #: enter the chain, or where the demuxer's units do in a graph that decodes nothing. A graph that
    #: resamples time ahead of its model names the model: a rate converter fills the lead it is not
    #: shown with copies of the frame it was, and every copy would still reach inference.
    seek_gate: str | None = None

    @property
    def opens_a_container(self) -> bool:
        return self.demux_downstream is not None

    @property
    def seek_gate_element(self) -> str:
        """The alias whose sink pad a key-unit seek is gated and checked on."""
        if self.seek_gate is not None:
            return self.seek_gate
        if self.decoded is not None:
            return self.decoded.downstream
        # Exactly one of the two is set, which construction has already checked.
        return str(self.demux_downstream or self.source_downstream)

    def __post_init__(self) -> None:
        declared = {name for name, _ in self.elements}
        required = _REQUIRED_ALIASES | (
            _CONTAINER_ALIASES if self.opens_a_container else frozenset()
        )
        missing = required - declared
        if missing:
            raise ValueError(
                f"{self.name}: a graph must declare {sorted(required)}, "
                f"missing {sorted(missing)}"
            )
        if self.opens_a_container == (self.source_downstream is not None):
            raise ValueError(
                f"{self.name}: set exactly one of demux_downstream and source_downstream; "
                "a graph either opens a container or links its source straight into the chain"
            )
        if self.opens_a_container and self.demux_media_prefix is None:
            raise ValueError(
                f"{self.name}: a graph that opens a container needs demux_media_prefix"
            )
        aliases = [
            (field, alias)
            for field, alias in (
                ("demux_downstream", self.demux_downstream),
                ("source_downstream", self.source_downstream),
            )
            if alias is not None
        ]
        if self.decoded is not None:
            aliases += [
                ("decoded.decoder", self.decoded.decoder),
                ("decoded.downstream", self.decoded.downstream),
            ]
        if self.seek_gate is not None:
            aliases.append(("seek_gate", self.seek_gate))
        for field_name, alias in aliases:
            if alias not in declared:
                raise ValueError(
                    f"{self.name}: {field_name} names {alias!r}, which is not a declared element"
                )
        for upstream, downstream in self.static_links:
            unknown = {upstream, downstream} - declared
            if unknown:
                raise ValueError(
                    f"{self.name}: static_links names {sorted(unknown)}, "
                    "which are not declared elements"
                )


@dataclass(frozen=True)
class GraphDiagnostics:
    """The per-operation types, codes, and strings the skeleton needs to report its failures.

    `state_wait` already carries the deadline, startup, and missing-stream reports, and they are
    reused here verbatim rather than restated: the pumping loop's deadline is the same failure as
    the state wait's, and a refused state change is the same startup report wherever it happens.
    Every code raised from this module is therefore one the operation already registered.

    **Each failure carries its own code**, following `StateWaitDiagnostics.missing_stream_code`.
    A single hardcoded one was wrong as soon as a second kind of operation arrived: a missing
    `gvadetect` or an unlinkable inference chain is `MODEL_PROFILE_UNAVAILABLE`, not corrupt
    media, and reporting the media as the cause would send a caller to re-encode a file that was
    never the problem. Two messages stay the skeleton's own, in the constants above, because all
    six operations agree on them: the container boundary it links itself, and an error posted on
    the bus by media it is reading.

    **A graph that reads no media names its own code for a bus error mid-run.** The default stays
    corrupt media, which is right for every graph that opens a source. `run_frame_ocr`'s recognition
    graph reads only canvases its adapter built, so an error posted there is the model not running as
    its profile declares, and saying the media is corrupt would send a caller to re-encode a file
    that decoded cleanly.
    """

    state_wait: StateWaitDiagnostics
    cancellation_type: type[BaseException]
    unavailable_code: str
    unavailable_message: str
    link_code: str
    link_message: str
    seek_code: str
    seek_message: str
    incomplete_code: str
    incomplete_message: str
    bus_error_code: str = "MEDIA_CORRUPT"
    bus_error_message: str = _PIPELINE_FAILED_MESSAGE

    @property
    def error_type(self) -> type[Exception]:
        return self.state_wait.error_type

    def unavailable(self) -> Exception:
        return self.error_type(self.unavailable_code, self.unavailable_message)

    def link_failed(self) -> Exception:
        return self.error_type(self.link_code, self.link_message)

    def seek_unavailable(self) -> Exception:
        return self.error_type(self.seek_code, self.seek_message)

    def incomplete(self) -> Exception:
        return self.error_type(self.incomplete_code, self.incomplete_message)


@dataclass(frozen=True)
class SeekRequest:
    """A flushing seek to a bounded range, issued from PAUSED before the graph plays.

    `accurate` picks between the only two flag pairs the operations here need, and they are not
    interchangeable. `KEY_UNIT` snaps to the access point at or before `start_ns` and decodes
    forward, which is what an operation reporting per-frame timestamps must do: an accurate seek
    starts the segment mid-frame, so the first buffer is clipped to the request and reports back
    exactly the time that was asked for — hiding the one error a reported actual timestamp exists
    to expose. An operation whose unit of output is a sample rather than a frame wants the
    accurate seek, because its boundary is the sample and not the access point.

    `stop_ns` is optional, and leaving it out is not the same request. A bounded seek makes the
    segment end the run, so an operation that stops *itself* — because it has taken the frame or
    the range it came for — must not also carry a stop, or the source runs out first and its own
    terminal outcome is replaced by an end of stream. An open-ended seek leaves the stop where
    the segment already had it, which is exactly what `seek_simple` issues.

    **`start_ns` is the first instant the operation needs, not where a key-unit seek is aimed.**
    The runner issues a key-unit seek `KEY_UNIT_SEEK_LEAD_NS` earlier and gates what arrives before
    `start_ns` (`SeekGate`), because a key-unit seek aimed at the instant itself can land after it.
    An accurate seek is issued exactly where it is asked for.

    Never hand one of these to a graph that ends in a muxer. A seek there corrupts the container
    at every placement while returning success and reaching a clean end of stream.
    """

    start_ns: int
    stop_ns: int | None
    accurate: bool

    @property
    def issued_start_ns(self) -> int:
        """Where the seek is actually aimed: the instant itself, or a lead before it for a key unit."""
        if self.accurate:
            return self.start_ns
        return max(0, self.start_ns - KEY_UNIT_SEEK_LEAD_NS)


#: How far ahead of the instant it needs a key-unit seek is aimed. **A key-unit seek aimed at the
#: instant can land after it.** Any B-frame encode presents each frame a composition offset after it
#: decodes. There, a target between a keyframe's decode time and its presentation time
#: selects that keyframe, the segment opens at its presentation time, and every frame presenting
#: before it is never delivered or arrives clipped. Measured in the pinned image: on
#: `tests/media/h264-bframes-4s.mp4` (66.7 ms offset) a seek to 3 s first decodes 3.067 s and the
#: frames at 3.000 s and 3.033 s never arrive; on the basketball development footage seeks to 30 s
#: and 100 s opened at 30.061 s and 100.056 s and clipped the frame they cut through.
#:
#: Aimed this far back, the selected keyframe decodes at or before `start - lead`, so it presents no
#: later than `start - lead + offset`, which is at or before `start` for every offset up to the lead.
#: The bound is the codec's: an H.264 or H.265 composition offset is its reorder depth in frames, at
#: most 16, times the frame period. Two seconds covers the full 16 at 8 frames a second and above, and
#: a three-frame reorder down to 1.5 frames a second. The two offsets measured here, the fixture's and
#: the PoC clip's, are both 66.7 ms. A seek that still lands after the instant, on a source past the
#: bound, is refused by `SeekGate` rather than answered late.
#:
#: **The price is the lead plus up to one whole group of pictures**, not the lead alone. The seek
#: snaps to the keyframe at or before `start - lead`, so it decodes from as far back as one group
#: before that, where an unled seek decoded at most one group. On a 6 s-GOP source a `sample_frames`
#: target at 6.5 s decoded 198 frames instead of 18. The gate drops those frames before conversion,
#: except in a graph that names a later gate (`GraphSpec.seek_gate`): the event analysis graph
#: converts, scales and rate-converts the lead on its way to the detector. Media Mechanics, under
#: Splitting and Cutting, records the measurements.
KEY_UNIT_SEEK_LEAD_NS = 2_000_000_000
_UNREACHABLE_START_MESSAGE = (
    "The source cannot be positioned before the requested start without losing frames."
)


@dataclass
class SeekGate:
    """What a key-unit seek lets through, and whether it landed where the operation can use it.

    Pure over the two facts a pad sees after the seek, the new segment's start and each buffer's
    presentation timestamp, so the unit layer proves the policy without media. The runner's pad probe
    only translates native events and buffers into calls here. It runs on the streaming thread, so it
    records a refusal rather than raising; the runner raises it.

    - **Before the seek's segment arrives, everything passes.** That is the pre-roll before the seek,
      which the flush discards.
    - **The first buffer after it always passes.** It gives the sink a buffer to pre-roll on, so
      reaching the running state never depends on a sink pre-rolling on an end of stream instead. The
      run then reaches the operation, which reports running out before an instant as the frame not
      found that it is. `run_frame_ocr`'s own selector found a startup failure without this frame. In
      `sample_frames` the frame was seeded away on 2026-10-12 and the verdict did not change, so the
      rule is kept as a guarantee and is not shown to be needed everywhere. Every operation already
      ignores a frame before the instant it asked for.
    - **After that, a frame presenting before `start_ns` is dropped and counted**, when the gate sits
      on decoded frames. On a graph that decodes nothing the gate only checks: such a graph is reading
      the units before the instant on purpose, to find the access point it may open at.
    - **A segment opening after `start_ns` is refused** whenever the lead was applied in full. A seek
      aimed at zero has nothing earlier to lose, so a first frame presenting after the instant there
      is the source's start rather than a frame skipped.
    """

    start_ns: int
    drops: bool
    guards: bool
    segment_start_ns: int | None = None
    dropped_frame_count: int = 0
    _first_passed: bool = False

    @property
    def refused(self) -> bool:
        return (
            self.guards
            and self.segment_start_ns is not None
            and self.segment_start_ns > self.start_ns
        )

    def segment(self, start_ns: int) -> None:
        """Record the first segment after the seek; a later one is the stream's own, not the seek's."""
        if self.segment_start_ns is None:
            self.segment_start_ns = start_ns

    def admits(self, pts_ns: int | None) -> bool:
        if self.segment_start_ns is None:
            return True
        if not self._first_passed:
            self._first_passed = True
            return True
        if not self.drops or pts_ns is None or pts_ns >= self.start_ns:
            return True
        self.dropped_frame_count += 1
        return False


@dataclass(frozen=True)
class Consumption:
    """What one call to `consume` did, and therefore what the runner does next.

    Three verdicts, and the third is why this is a value rather than the boolean it replaced: an
    operation that has what it came for has to be able to stop a run the source would otherwise
    keep feeding, **and to name the outcome that stopping publishes**. Without it, every
    operation had to be an end-of-stream one, and the two that are not each kept a private copy
    of this whole skeleton instead.

    Construct one through `READ_THE_BUS`, `CONSUME_AGAIN`, or `completed_with`, never by field.
    """

    more_waiting: bool = False
    completed_as: str | None = None


#: Nothing is waiting, so the bus read decides whether this run continues.
READ_THE_BUS = Consumption()
#: More output is already queued, so come straight back rather than reading the bus this pass.
CONSUME_AGAIN = Consumption(more_waiting=True)


def completed_with(outcome: str) -> Consumption:
    """Stop pumping and publish `outcome` as the bus outcome: the operation is complete.

    The string is the operation's own terminal vocabulary — `"range-complete"` for a range that
    has been covered, `"selected-frame"` for a search that found its frame — and the operation's
    published contract seals which ones a caller can be shown. Nothing here validates it, for
    the same reason the element graph is the operation's: this module does not own that word.
    """
    return Consumption(completed_as=outcome)


@dataclass(frozen=True)
class _Graph:
    """The three things every phase of a run operates on, named once instead of threaded.

    `elements` is deliberately mutable and owned by `run`, which clears it during teardown: the
    dynamic linkers resolve their downstream pads out of this same dictionary, so emptying it is
    what drops their native pad references.
    """

    pipeline: Any
    elements: dict[str, Any]
    lifecycle: GstPipelineLifecycle


@dataclass
class BusState:
    """The bus outcome, kept where the runner can read it after the pumping loop raised.

    Failures are decorated with it only once cleanup has run, so it cannot travel out on the
    return value: an operation that ends on a bus error has no return value.
    """

    outcome: str | None = None
    #: A completion the operation declared while its sink was drained on the way to PLAYING. The
    #: pump publishes it on its first pass, after the cancellation and deadline checks every run
    #: makes once it is playing, so finishing early never skips them.
    drained_completion: str | None = None


@dataclass(frozen=True)
class GraphOutcome:
    """What a completed run proved, for the operation to publish alongside its own results."""

    bus_outcome: str
    pipeline_final_state: str
    gstreamer_version: str
    #: Decoded frames a key-unit seek's gate dropped ahead of the requested start. They were decoded,
    #: so an operation reporting what it decoded adds them to what it counted itself.
    dropped_before_start_count: int = 0


class GraphOperation(Protocol):
    """The per-operation half of a graph run — everything the skeleton does not own."""

    #: Whether `consume` itself waits for output. When it does, the runner reads the bus without
    #: blocking, because the wait has already happened; when it does not — output arrives on a
    #: pad probe instead, and `consume` has nothing to do — the bus read is what waits. Exactly
    #: one of the two must block, or the loop either spins on the CPU or waits twice an iteration.
    waits_for_output: bool

    def configure(self, gst: Any, elements: dict[str, Any]) -> None:
        """Set every element property. Called once the graph exists and before it is added."""

    def attach(self, gst: Any, elements: dict[str, Any], lifecycle: GstPipelineLifecycle) -> None:
        """Add pad probes, registering each with `lifecycle`, and keep what `consume` needs."""

    def seek(self, gst: Any) -> SeekRequest | None:
        """The range to seek to, or None to play from the start without a seek."""

    def reset(self) -> None:
        """Discard everything accumulated during pre-roll. Called only when a seek follows.

        Reaching PAUSED has already run the probes, so anything counted by then describes
        buffers before the range the caller asked for and would report a range starting early.
        """

    def consume(self, slice_ns: int) -> Consumption:
        """Take up to `slice_ns` worth of output, and say what the runner should do next.

        Return `READ_THE_BUS` when nothing more is waiting, `CONSUME_AGAIN` when output is
        already queued and the bus read should be skipped this pass, or `completed_with(...)`
        when this operation has what it came for and the run should stop.
        """

    def end_of_stream(self) -> None:
        """Raise unless running out of source is this operation's success condition.

        Only the operation knows. An operation that copies or measures a whole range has
        succeeded when the source ends; one searching for a single frame has *failed*, and says
        so with its own registered code. The runner has already recorded the `"eos"` outcome
        when this is called, so the failure carries it.
        """

    def finish(self) -> None:
        """Complete the output and raise if it was incomplete.

        Called once the pipeline has reached its terminal state and before any native reference
        is dropped, on the completion path only. That position is the contract: structured
        inference metadata may only be read off a buffer after the pipeline has stopped, and a
        failure raised here is still decorated with the bus outcome and terminal state, because
        the runner decorates after cleanup either way.
        """

    def release(self) -> None:
        """Drop every native reference kept by `attach`. One survivor keeps the pipeline alive
        past its terminal state, so this runs on every path including cancellation."""


class GraphRunner:
    """Builds, starts, pumps, and tears down one operation's graph.

    One instance per adapter, reused across requests: it holds only what the adapter holds. All
    per-request state lives in the `run` frame or in the operation, so concurrent runs share
    nothing.
    """

    def __init__(
        self,
        spec: GraphSpec,
        diagnostics: GraphDiagnostics,
        *,
        clock: Callable[[], int],
        observer: Callable[[str], None] | None = None,
    ) -> None:
        self._spec = spec
        self._diagnostics = diagnostics
        self._clock = clock
        self._observer = observer

    def run(
        self,
        gst: Any,
        operation: GraphOperation,
        *,
        stream_index: int,
        timeout_seconds: float,
        interruptions: list[Any],
    ) -> GraphOutcome:
        pipeline = gst.Pipeline.new(self._spec.name)
        if pipeline is None:
            # Raised before any lifecycle exists, so this failure carries no bus outcome and no
            # terminal state — there was never a pipeline to have one.
            raise self._diagnostics.unavailable()
        lifecycle = GstPipelineLifecycle(pipeline, gst, self._observer)
        version = gst.version_string().removeprefix("GStreamer ")
        deadline_ns = self._clock() + int(timeout_seconds * gst.SECOND)
        graph = _Graph(pipeline=pipeline, elements={}, lifecycle=lifecycle)
        bus_state = BusState()
        failure = None
        gate = None
        try:
            linker = self._build(gst, graph, operation, stream_index)
            started = self._start(gst, graph, linker, operation, deadline_ns)
            gate = started.gate
            bus_state.drained_completion = started.completed_as
            self._pump(gst, graph, operation, deadline_ns, bus_state)
        except (self._diagnostics.error_type, self._diagnostics.cancellation_type) as error:
            failure = error
        finally:
            harvest_failure = self._teardown(graph, operation, complete=failure is None)
            graph = None
            pipeline = None
        failure = failure or harvest_failure

        if failure is not None:
            # A failure raised out of a bounded wait may already carry the outcome it observed
            # there, and the run recorded none of its own before the pumping loop began.
            failure.bus_outcome = failure.bus_outcome or bus_state.outcome
            failure.pipeline_final_state = lifecycle.final_state
            failure.gstreamer_version = version
            if isinstance(failure, self._diagnostics.cancellation_type):
                interruptions.append(failure)
            raise failure
        # Success is a positive assertion, never the absence of an exception. An outcome is
        # recorded only on an exit the operation sanctioned — its own completion, or an end of
        # stream it accepted — so this asserts the run ended a way the operation named, without
        # this module deciding which word that was.
        if lifecycle.final_state != "NULL" or bus_state.outcome is None:
            raise self._diagnostics.incomplete()
        return GraphOutcome(
            bus_outcome=bus_state.outcome,
            pipeline_final_state=lifecycle.final_state,
            gstreamer_version=version,
            dropped_before_start_count=0 if gate is None else gate.dropped_frame_count,
        )

    def _teardown(
        self, graph: _Graph, operation: GraphOperation, *, complete: bool
    ) -> Exception | None:
        """Reach the terminal state, finish, then drop every native reference — whatever failed.

        Each drop runs even when an earlier step raised. A fault in the controller must not also
        cost the operation its cleanup: one surviving reference keeps the pipeline alive past its
        terminal state, so the drops are not optional on the strength of `close()` succeeding.

        The order is fixed, and all three positions in it are load-bearing. `close()` comes first
        because it removes the pad probes, and a probe that fired after the operation had released
        its toolkit handle would run against `None`. `finish()` comes next, on the completion path
        only: it is where an operation reads what only a stopped pipeline can give — structured
        inference metadata off a buffer — and it still has its references because `release()` has
        not run. A domain failure it raises is returned rather than propagated, so the caller
        decorates it with the diagnostics cleanup has just produced.
        """
        failure = None
        try:
            graph.lifecycle.close()
            if complete:
                operation.finish()
        except (self._diagnostics.error_type, self._diagnostics.cancellation_type) as error:
            failure = error
        finally:
            try:
                operation.release()
            finally:
                graph.elements.clear()
        return failure

    def _build(
        self,
        gst: Any,
        graph: _Graph,
        operation: GraphOperation,
        stream_index: int,
    ) -> StreamGate:
        spec = self._spec
        pipeline, elements, lifecycle = graph.pipeline, graph.elements, graph.lifecycle
        # Both linkers resolve their downstream pad lazily, so neither holds a native pad
        # reference past `elements.clear()`.
        demux_linker = DemuxStreamLinker(
            gst,
            spec.demux_media_prefix,
            stream_index,
            lambda: elements[spec.demux_downstream].get_static_pad("sink"),
        )
        elements.update(
            (name, gst.ElementFactory.make(factory, name)) for name, factory in spec.elements
        )
        if any(element is None for element in elements.values()):
            raise self._diagnostics.unavailable()

        operation.configure(gst, elements)
        for element in elements.values():
            pipeline.add(element)

        gate = self._link_source(spec, elements, lifecycle, demux_linker)
        for upstream_name, downstream_name in spec.static_links:
            if not elements[upstream_name].link(elements[downstream_name]):
                raise self._diagnostics.link_failed()
        if spec.decoded is not None:
            # A remux has no second dynamic pad to wait for: nothing decodes, so nothing exposes a
            # raw pad, and listening for one would be waiting for an event that never comes.
            raw_linker = RawStreamLinker(
                spec.decoded.media_prefix,
                lambda: elements[spec.decoded.downstream].get_static_pad("sink"),
            )
            decoder = elements[spec.decoded.decoder]
            lifecycle.track_handler(decoder, decoder.connect("pad-added", raw_linker.link))
        operation.attach(gst, elements, lifecycle)
        return gate

    def _link_source(
        self,
        spec: GraphSpec,
        elements: dict[str, Any],
        lifecycle: GstPipelineLifecycle,
        demux_linker: DemuxStreamLinker,
    ) -> StreamGate:
        """Link the source, either into a demuxer or straight into the chain.

        The failure is the container boundary's either way, and reported as the media's rather than
        the operation's chain: a source that will not link to what follows it is a file problem.
        """
        target = "demux" if spec.opens_a_container else str(spec.source_downstream)
        if not elements["source"].link(elements[target]):
            raise self._diagnostics.error_type("MEDIA_CORRUPT", _SOURCE_LINK_MESSAGE)
        if not spec.opens_a_container:
            return _StaticSourceGate()
        lifecycle.track_handler(
            elements["demux"], elements["demux"].connect("pad-added", demux_linker.link)
        )
        return demux_linker

    def _start(
        self,
        gst: Any,
        graph: _Graph,
        linker: StreamGate,
        operation: GraphOperation,
        deadline_ns: int,
    ) -> "_Started":
        """Reach the running state, through PAUSED and a seek when the operation wants one.

        Returns the key-unit seek's gate, whose count the outcome reports, and any completion the
        operation declared while its sink was drained on the way to PLAYING (`_SinkDrain`). A
        refusal the gate recorded is raised once the running state is announced: the graph did
        start, and the lifecycle sequence has to say so.
        """
        pipeline = graph.pipeline
        seek = operation.seek(gst)
        drain = _SinkDrain(
            operation,
            appsinks=tuple(
                graph.elements[alias]
                for alias, factory in self._spec.elements
                if factory == "appsink"
            ),
        )
        waiting = _Waiting(pipeline=pipeline, linker=linker, deadline_ns=deadline_ns)
        if seek is None:
            self._reach(gst, waiting, gst.State.PLAYING, drain)
        else:
            self._reach(gst, waiting, gst.State.PAUSED)
        gate = None
        if seek is not None:
            operation.reset()
            gate = self._gate(gst, graph, seek)
            drain.gate = gate
            self._seek(gst, pipeline, seek)
            self._reach(gst, waiting, gst.State.PLAYING, drain)
        if self._observer is not None:
            # The operation announces reaching the running state itself, once its own bounded
            # wait has confirmed it; the controller announces only a terminal state it reached.
            self._observer("PLAYING")
        if gate is not None and gate.refused:
            # Read only now: the seek's segment reaches the gate ahead of the buffer the sink
            # pre-rolls on, so it has arrived by the time the running state is confirmed.
            raise self._diagnostics.error_type("UNSUPPORTED_MEDIA", _UNREACHABLE_START_MESSAGE)
        return _Started(gate=gate, completed_as=drain.completed_as)

    def _gate(self, gst: Any, graph: _Graph, seek: SeekRequest) -> SeekGate | None:
        """Probe a key-unit seek's gate onto the graph, registered with the lifecycle like any probe.

        Added after the pre-roll and before the seek, so the segment it reads first is the seek's.
        An accurate seek gets none: it is satisfied where it is aimed (`SeekRequest`).
        """
        if seek.accurate:
            return None
        gate = SeekGate(
            start_ns=seek.start_ns,
            drops=self._spec.decoded is not None,
            guards=seek.issued_start_ns > 0,
        )
        pad = graph.elements[self._spec.seek_gate_element].get_static_pad("sink")
        graph.lifecycle.track_probe(
            pad,
            pad.add_probe(
                gst.PadProbeType.BUFFER | gst.PadProbeType.EVENT_DOWNSTREAM,
                _seek_gate_probe(gst, gate),
            ),
        )
        return gate

    def _seek(self, gst: Any, pipeline: Any, seek: SeekRequest) -> None:
        """Issue the flushing seek, reporting a refused one as the operation's own failure."""
        flags = gst.SeekFlags.FLUSH | (
            gst.SeekFlags.ACCURATE if seek.accurate else gst.SeekFlags.KEY_UNIT
        )
        stop_type = gst.SeekType.NONE if seek.stop_ns is None else gst.SeekType.SET
        if not pipeline.seek(
            1.0,
            gst.Format.TIME,
            flags,
            gst.SeekType.SET,
            seek.issued_start_ns,
            stop_type,
            0 if seek.stop_ns is None else seek.stop_ns,
        ):
            raise self._diagnostics.seek_unavailable()

    def _reach(
        self, gst: Any, waiting: "_Waiting", state: Any, drain: "_SinkDrain | None" = None
    ) -> None:
        """Request `state` and wait for it boundedly, draining the sink between polls if given.

        The drain rides on the cancellation check because that is the one hook the shared wait
        calls on every pass, before it blocks on the next state poll.
        """
        pipeline, linker = waiting.pipeline, waiting.linker
        if pipeline.set_state(state) == gst.StateChangeReturn.FAILURE:
            raise self._diagnostics.state_wait.startup()

        def between_polls() -> None:
            self._check_cancelled()
            if drain is not None:
                drain()

        wait_for_state(
            pipeline,
            gst,
            state,
            deadline_ns=waiting.deadline_ns,
            clock=self._clock,
            check_cancelled=between_polls,
            requested_stream_absent=lambda: linker.requested_stream_absent,
            diagnostics=self._diagnostics.state_wait,
        )

    def _pump(
        self,
        gst: Any,
        graph: _Graph,
        operation: GraphOperation,
        deadline_ns: int,
        bus_state: BusState,
    ) -> None:
        """Take output and read the bus in short slices until the run has an ending.

        There are three of those, and only the first is this module's own: an error posted by the
        media, an end of stream the operation accepts or refuses, and the operation declaring
        itself complete. A loop with only the first two cannot serve an operation that has taken
        what it came for, which is the whole reason two adapters could not use this skeleton.
        """
        bus = graph.pipeline.get_bus()
        message_mask = gst.MessageType.ERROR | gst.MessageType.WARNING | gst.MessageType.EOS
        while True:
            self._check_cancelled()
            remaining_ns = max(0, deadline_ns - self._clock())
            if remaining_ns == 0:
                raise self._diagnostics.state_wait.deadline()
            if bus_state.drained_completion is not None:
                bus_state.outcome = bus_state.drained_completion
                return
            # A tenth of a second bounds every wait in the loop, so cancellation and the
            # deadline are both observed promptly and neither needs a sleep.
            slice_ns = min(remaining_ns, gst.SECOND // 10)
            consumption = operation.consume(slice_ns)
            if consumption.completed_as is not None:
                bus_state.outcome = consumption.completed_as
                return
            if consumption.more_waiting:
                continue
            message = (
                bus.pop_filtered(message_mask)
                if operation.waits_for_output
                else bus.timed_pop_filtered(slice_ns, message_mask)
            )
            if message is None or message.type == gst.MessageType.WARNING:
                continue
            message_type = message.type
            # The failure raised below travels with this frame in its traceback, and a message
            # references its source element and so the pipeline. Drop it before raising, exactly
            # as `wait_for_state` does.
            del message
            if message_type == gst.MessageType.ERROR:
                bus_state.outcome = "error"
                # Corrupt media, with no missing-stream discrimination left to make: this graph
                # pre-rolls only through the pad the demux linker connected, so reaching the
                # running state above is already evidence that the requested stream linked.
                # `wait_for_state` owns that discrimination and makes it from the linker's
                # positive evidence; deciding it here from `not linked` would name a pipeline
                # that failed for its own reasons an absent stream.
                raise self._diagnostics.error_type(
                    self._diagnostics.bus_error_code, self._diagnostics.bus_error_message
                )
            bus_state.outcome = "eos"
            # Recorded before asking, so an operation for which the source running out is a
            # failure reports that failure against the outcome that caused it.
            operation.end_of_stream()
            return

    def _check_cancelled(self) -> None:
        raise_on_cancellation(self._diagnostics.cancellation_type)


#: How long one pull waits while the pipeline is reaching PLAYING, and how many pulls one pass
#: between state polls may take. **Zero: a drain never waits.** The deadlock it breaks has samples
#: queued already, and anywhere else — a sink still PAUSED returns none — a waiting pull only delays
#: noticing the state change: at 10 ms a pull, a still-image detection overran a one-second budget.
#: Several pulls, because a blocked inference element may hold more outputs than one slot releases.
_DRAIN_SLICE_NS = 0
_DRAIN_PULLS_PER_POLL = 8


@dataclass
class _SinkDrain:
    """Pulls an appsink operation's output between the polls of a wait for PLAYING.

    **Waiting for PLAYING without pulling is a deadlock with `gvadetect`**, measured in the pinned
    image on 2026-10-12 with native backtraces of a stalled `track_objects` run after a flushing
    seek. A non-live bin moves its children to PLAYING from the sink upstream, on its own async
    thread. The sink was already PLAYING and full at its `max-buffers`, the queues behind it full,
    and `gvadetect`'s own PAUSED-to-PLAYING state change (`gva_base_inference_change_state`) was
    pushing its finished outputs downstream from inside that change, so it blocked on the full queue.
    Its inference completion callback waited on the lock that push held, its streaming thread's
    flush waited on that callback, and the pipeline never reached PLAYING — while this runner, waiting
    for PLAYING before its first pull, freed nothing. It needs enough outputs to finish before the
    bin reaches `gvadetect`, so it showed only when other work slowed the bin's thread: it stalled 6
    of 14 runs of the late-landing `track_objects` node, 2 of 3 with three copies running at once.

    Pulling here is the operation's own `consume`, so a frame taken early is recorded exactly as one
    taken in the pumping loop. An operation fed by a probe has nothing to pull and is left alone; a
    completion the operation declares here ends the run once PLAYING is confirmed.
    """

    operation: "GraphOperation"
    #: The graph's appsinks, pulled directly once nothing more may reach the operation.
    appsinks: tuple[Any, ...] = ()
    #: The key-unit seek's gate, once the seek is issued: a refused one's frames are never consumed.
    gate: SeekGate | None = None
    completed_as: str | None = None

    def __call__(self) -> None:
        if not self.operation.waits_for_output:
            return
        for _ in range(_DRAIN_PULLS_PER_POLL):
            if self._discarding:
                if not self._discard():
                    return
                continue
            consumption = self.operation.consume(_DRAIN_SLICE_NS)
            if consumption.completed_as is not None:
                self.completed_as = consumption.completed_as

    @property
    def _discarding(self) -> bool:
        """Whether the sink is emptied without the operation seeing it.

        After a completion, because the operation must see nothing past what it came for — a
        capture would overwrite its frame and tracking would record frames past its range — and yet
        a sink left to refill re-creates the deadlock. After a refusal, checked before every pull,
        because a refused segment has lost frames and must not be handled at all.
        """
        return self.completed_as is not None or (self.gate is not None and self.gate.refused)

    def _discard(self) -> bool:
        """Pull one sample from each appsink and drop it; whether any was there."""
        pulled = False
        for sink in self.appsinks:
            sample = sink.emit("try-pull-sample", _DRAIN_SLICE_NS)
            pulled = pulled or sample is not None
            # A sample outliving the run keeps the pipeline alive past its terminal state.
            del sample
        return pulled


@dataclass(frozen=True)
class _Waiting:
    """What every bounded state wait of one run shares."""

    pipeline: Any
    linker: StreamGate
    deadline_ns: int


@dataclass(frozen=True)
class _Started:
    gate: SeekGate | None
    completed_as: str | None


def _seek_gate_probe(gst: Any, gate: SeekGate) -> Callable[[Any, Any], Any]:
    """The native side of `SeekGate`: one probe for the segment event and the buffers after it."""

    def probe(_pad: Any, info: Any) -> Any:
        if info.type & gst.PadProbeType.BUFFER:
            buffer = info.get_buffer()
            pts = buffer.pts if buffer is not None else gst.CLOCK_TIME_NONE
            admitted = gate.admits(None if pts == gst.CLOCK_TIME_NONE else int(pts))
            return gst.PadProbeReturn.OK if admitted else gst.PadProbeReturn.DROP
        event = info.get_event()
        if event is not None and event.type == gst.EventType.SEGMENT:
            gate.segment(int(event.parse_segment().start))
        return gst.PadProbeReturn.OK

    return probe
