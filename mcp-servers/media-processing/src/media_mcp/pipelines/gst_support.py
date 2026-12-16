# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Scaffolding shared by the GStreamer adapters.

Every helper here takes the toolkit handle (`gst`) as an ordinary parameter, so the native
bindings stay imported inside the worker function body that calls it and the fast test layers
keep running on a bare host. `initialize_gst` is the exception: it imports the bindings itself, in
its own body, because loading them is its job, and the worker calls it before its own imports.

What lives here is the mechanics the media-pipeline rule specifies identically for every
operation: the process-wide loading and initialization of the bindings, the blocking-worker
boundary and its interruption translation, the bounded state
poll that also polls the bus, dynamic-pad linking, and the per-request inference instance
identity and per-role thread configuration that every operation carrying a model stage needs.
What does *not* live here is the
element graph — element sets are pinned per operation and asserted as lineage, so each
adapter constructs its own.
"""

import traceback
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from itertools import count
from threading import Lock
from types import MappingProxyType
from typing import Any, TypeVar, get_args

from anyio import from_thread, get_cancelled_exc_class, to_thread

from media_mcp.pipelines.models import ImageProfileRole, InferencePrecision

ResultT = TypeVar("ResultT")

#: The roles a thread count may name: every image model role, each of which runs in a DL Streamer
#: inference element.
INFERENCE_ROLES: tuple[str, ...] = get_args(ImageProfileRole)


@dataclass(frozen=True)
class InferenceThreads:
    """How many CPU inference threads each model role's element compiles with.

    A role absent here keeps the plugin's own default, and so does every role when the value is
    empty — which is what an unconfigured deployment runs, with no engine configuration on any
    element at all.

    The rules live here rather than at the configuration boundary so that a value built in code is
    held to the same ones: the element refuses an engine configuration only when its instance is
    created, so a bad count left to the element becomes the first request's startup failure.
    """

    counts: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        unknown = sorted(set(self.counts) - set(INFERENCE_ROLES))
        if unknown:
            raise ValueError(
                f"names an unknown model role ({', '.join(unknown)}); the roles are {', '.join(INFERENCE_ROLES)}"
            )
        for role, threads in self.counts.items():
            # `bool` is an `int`, and `True` threads is a typo rather than a count.
            if type(threads) is not int or threads <= 0:  # pylint: disable=unidiomatic-typecheck  # isinstance would admit a bool
                raise ValueError(f"needs a positive integer thread count for {role}")
        object.__setattr__(self, "counts", MappingProxyType(dict(self.counts)))

    @classmethod
    def parse(cls, text: str) -> "InferenceThreads":
        """Read `role:count[,role:count...]`. Blank text is the default: every role unset."""
        if not text.strip():
            return cls()
        counts: dict[str, int] = {}
        for entry in text.split(","):
            role, separator, threads = (part.strip() for part in entry.partition(":"))
            if not separator or not role:
                raise ValueError(f"entry {entry.strip()!r} must be role:count")
            if role in counts:
                raise ValueError(f"names {role} more than once")
            if not threads.isdigit():
                raise ValueError(f"needs a positive integer thread count for {role}")
            counts[role] = int(threads)
        return cls(counts)

    def for_role(self, role: str) -> int | None:
        return self.counts.get(role)


def inference_engine_config(threads: int | None, *, precision: InferencePrecision | None = None) -> str | None:
    """The `ie-config` value for one inference element, or None to leave the element's default.

    **CPU pinning is always switched off with a thread count, and is not a knob.** Measured in the
    pinned image: with pinning left on, every instance in the process pins its threads
    to the same first cores, so three concurrent pipelines at 16/8/8 threads shared 13.6 cores and
    ran 2.5 times slower than with pinning off. A thread count is only ever useful alongside it.

    A profile's precision hint follows the thread keys in the same string, because the element takes
    one `ie-config`. That order is the one measured: with threads, pinning off and `f32`
    together, 600 of 600 reads matched `f32` alone.
    """
    entries = []
    if threads is not None:
        entries += [f"INFERENCE_NUM_THREADS={threads}", "ENABLE_CPU_PINNING=NO"]
    if precision is not None:
        entries.append(f"INFERENCE_PRECISION_HINT={precision}")
    return ",".join(entries) or None


def configure_inference_threads(
    element: Any,
    threads: InferenceThreads,
    role: str,
    *,
    precision: InferencePrecision | None = None,
) -> None:
    """Apply `role`'s thread count and the profile's precision hint to one inference element.

    Leaves the element untouched when neither is set, so an unconfigured deployment running a
    profile that pins no precision builds exactly the element it always did. The role is the
    adapter's to name, because it is a fact of what that element runs rather than of the profile
    that supplied its bytes; the precision is the profile's, because it decides what the model reads.
    """
    config = inference_engine_config(threads.for_role(role), precision=precision)
    if config is not None:
        element.set_property("ie-config", config)


#: Every GObject namespace the server's native code imports, at the version it requires: the adapters'
#: own, which `tests/unit/test_gst_native_bindings.py` reads from their source, and the ones DL Streamer's
#: `gstgva` package imports, which `tests/integration/test_gst_initialization.py` checks in the image.
NATIVE_NAMESPACES: Mapping[str, str] = MappingProxyType(
    {
        "DLStreamerMeta": "1.0",
        "GLib": "2.0",
        "GObject": "2.0",
        "Gst": "1.0",
        "GstAnalytics": "1.0",
        "GstApp": "1.0",
        "GstAudio": "1.0",
        "GstPbutils": "1.0",
        "GstVideo": "1.0",
    }
)

_native_bindings = Lock()


def initialize_gst() -> None:
    """Load the GObject bindings and initialize GStreamer, under one lock for the whole process.

    Every adapter calls this first in its worker body, before its own native imports, and nothing else
    initializes GStreamer. Two things race when a fresh server's first requests overlap, each measured
    in the pinned image:

    - **A bare `Gst.init`.** A second thread's call returns while the first is still loading the plugin
      registry, and its first element fails with `MissingPluginError: No such element: filesrc`: four
      threads calling it at once failed three in each of three runs.
    - **A first `from gi.repository import ...`.** PyGObject publishes a namespace in `sys.modules`
      before it has finished loading that namespace's overrides, so a thread importing it alongside
      another can be handed the half-built module and fail on `'gi.repository.GLib' object has no
      attribute 'Idle'`. With `Gst.init` serialized and the imports not, 10 of 20 fresh processes
      making 32 overlapping first calls still failed that way.

    So the lock covers both, and loads every namespace in `NATIVE_NAMESPACES` before any adapter's own
    import runs. Those imports then find each namespace fully loaded, which is why the list has to be
    complete: a namespace missing from it is loaded unlocked on first use and reopens the race. Later
    calls load nothing and the library returns at once from a second `init`, so taking the lock on every
    request costs little. The imports are here, inside a function the worker calls, so nothing native
    loads when a module is imported and the fast layers keep running on a bare host.
    """
    with _native_bindings:
        _load_native_bindings().init(None)


def _load_native_bindings() -> Any:
    """Import every namespace in `NATIVE_NAMESPACES`, and return the `Gst` one.

    This is the `from gi.repository import ...` statement the adapters write, with the names supplied
    at run time, so it loads exactly as theirs do. It also keeps their unit tests' substitution working:
    a stand-in `gi.repository` that is a plain module rather than a package has its attributes read and
    nothing imported, and a missing typelib in the real one raises rather than being skipped.
    """
    # pylint: disable=import-outside-toplevel  # the bindings load only on the native thread, never at import
    import gi

    for namespace, version in NATIVE_NAMESPACES.items():
        gi.require_version(namespace, version)
    return __import__("gi.repository", fromlist=list(NATIVE_NAMESPACES)).Gst


#: Never restarted for the life of the process, which is what the identity below needs.
_inference_instances = count(1)


def inference_instance_id() -> str:
    """A `model-instance-id` no other element in this process has ever declared.

    Inference state is shared between every element declaring the same id, and this repository
    has no long-lived owner for such an instance: each is built, used, and torn down by one
    request. So the identity has to be unrepeatable across the *process*, not merely distinct
    among the elements alive right now.

    **An object address is not that, and reads as though it were.** The operation object is
    finalized before the next request builds its own, so CPython hands the same address back:
    measured in the pinned container, eight sequential captures declared *one* id between them
    under the address form and eight under this one. Repetition was harmless only while nothing
    was alive to share with — the moment a teardown outlives its bounded `NULL` transition, the
    next request attaches to the wedged instance instead of building its own.

    A counter rather than a random token because it is reproducible in a log and cannot collide,
    and process-local because the plugin's instance registry is. `next` on an `itertools.count`
    is atomic, so the worker threads that run pipelines need no lock around it.
    """
    return f"media-mcp-{next(_inference_instances)}"


async def run_native(
    worker: Callable[..., ResultT],
    *args: Any,
    interruptions: list[Any],
) -> ResultT:
    """Run `worker(*args, interruptions)` on a thread cancellation waits for.

    `abandon_on_cancel=False` is mandatory on any worker touching native bindings: the
    permissive default lets the coroutine return while native teardown is still running,
    which produces failures in whatever runs next.

    The worker signals that *it* observed the cancellation by appending its own domain
    cancellation exception — carrying the bus outcome and terminal pipeline state it
    gathered during cleanup — to `interruptions`. That exception is then raised in place of
    the bare cancellation, so the diagnostics survive. When the worker recorded nothing, the
    original cancellation propagates untouched. Each such exception must expose a
    `cancelled` attribute; the service records the outcome and re-raises that original
    exception, or the cancel scope never unwinds.

    A failure leaves the worker thread only after `_released_on_failure` has let go of every
    native reference its traceback held; that function says why the thread matters.
    """
    try:
        return await to_thread.run_sync(_released_on_failure, worker, *args, interruptions, abandon_on_cancel=False)
    except get_cancelled_exc_class() as cancelled:
        if not interruptions:
            raise
        interruption = interruptions[0]
        interruption.cancelled = cancelled
        raise interruption from cancelled


def _released_on_failure(worker: Callable[..., ResultT], *args: Any) -> ResultT:
    """Run `worker`, and on failure drop the native references its traceback holds, on this thread.

    **A failure's traceback keeps every frame it passed through alive, and those frames hold the
    pipeline** — the runner's lifecycle controller, the startup wait's `pipeline`, the pump's graph
    and bus, a consumer's last buffer. The runner also keeps the failure in a local of its own
    frame, so the frames and the exception form a reference cycle that nothing frees when the
    service drops the exception: the next cyclic collection does, on whichever thread runs it.
    Releasing a request-owned inference pipeline destroys its compiled model, which takes hundreds
    of milliseconds. Measured in the pinned image, that collection ran on the event-loop thread
    and stalled the loop for 0.4 s per failed `detect_video_events` call, where a successful call
    released the same pipeline here, on the worker, before returning.

    So the frames are cleared here, before the failure crosses to the loop: the pipeline's last
    reference then dies on this thread, through its GObject wrapper, which releases the GIL while
    the model is destroyed. The traceback itself survives, so a report still names every line; only
    the frames' locals go. The frame running this function is still executing and is skipped,
    which is why nothing native may be bound here.
    """
    try:
        return worker(*args)
    except BaseException as failure:
        _clear_failure_frames(failure)
        raise


def _clear_failure_frames(failure: BaseException) -> None:
    """Clear the frames of `failure`'s traceback and of every exception it was chained from."""
    pending: list[BaseException | None] = [failure]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        traceback.clear_frames(current.__traceback__)
        pending.extend((current.__cause__, current.__context__))


def raise_on_cancellation(
    interruption_type: Callable[[BaseException], BaseException],
) -> None:
    """Translate a pending cancellation into the operation's own cancellation exception.

    Called between short polls inside the worker. Cancellation classes derive from the base
    exception type, so this catch is deliberately broad and re-raises rather than swallowing.
    """
    try:
        from_thread.check_cancelled()
    except BaseException as cancelled:
        raise interruption_type(cancelled) from cancelled


@dataclass(frozen=True)
class AccessUnit:
    """One encoded buffer as a pure decider needs it, with nothing native left in it.

    Shared because every operation that copies compressed video reads the same five facts off a
    buffer and then decides with no bindings in reach: clipping a range and chunking a source both
    do, and a second copy of this translation is how the two would drift apart.

    **The decode timestamp is here because presentation timestamps alone cannot describe a stream
    that reorders.** A B-frame arrives after the frame it references and presents before it, so a
    decision reading only `pts_ns` drops a reference and then admits the frames that need it —
    Decode timestamps are recorded for exactly this.
    Either timestamp may be absent, because an unknown native timestamp is a null and never a zero.

    **A codec access point is the *absence* of the delta-unit flag**, which is why nothing decodes to
    read one: a decoder consumes that flag without propagating it.
    """

    pts_ns: int | None
    dts_ns: int | None
    duration_ns: int | None
    access_point: bool
    discontinuity: bool


def access_unit(gst: Any, buffer: Any) -> AccessUnit:
    """Translate one native buffer, which is all a pad probe over encoded data has to do."""

    return AccessUnit(
        pts_ns=None if buffer.pts == gst.CLOCK_TIME_NONE else int(buffer.pts),
        dts_ns=None if buffer.dts == gst.CLOCK_TIME_NONE else int(buffer.dts),
        duration_ns=(None if buffer.duration == gst.CLOCK_TIME_NONE else int(buffer.duration)),
        access_point=not buffer.has_flags(gst.BufferFlags.DELTA_UNIT),
        discontinuity=buffer.has_flags(gst.BufferFlags.DISCONT),
    )


#: The message every tool that decodes video frames refuses a broken decoded timeline with.
TIMESTAMP_DISCONTINUITY = "The video stream contains a timestamp discontinuity."


@dataclass
class FrameTimestampTracker:
    """The discontinuity rule for decoded frames: each must present strictly after the one before.

    A flagged discontinuity breaks the run too, except on the first frame observed, which every
    stream and every flushing seek flags. Decoded output presents in order even from a B-frame
    source, so a timestamp that does not advance is a defect of the source, never of reordering.
    """

    previous_pts_ns: int | None = None

    def observe(self, pts_ns: int, *, discontinuity: bool = False) -> bool:
        if self.previous_pts_ns is not None and (discontinuity or pts_ns <= self.previous_pts_ns):
            return False
        self.previous_pts_ns = pts_ns
        return True


class DecodedTimestampGuard:
    """`FrameTimestampTracker` over the decoded frames one range or set of instants is answered from.

    It judges from the first frame presenting at or after `start_ns` to the first at or after
    `end_ns`, so a break among the frames a key-unit seek's lead decodes before the start is not the
    range's. The tracker still follows those frames, so a break *into* the range is caught. A single
    frame stamped at or past `end_ns` closes the window early, which costs nothing: it is also the
    frame that tells the operation its range is covered. A frame with no timestamp is left to the
    operation, which already decides what one means.

    **While a seek is pending it judges nothing**, because what crosses its pad then is the pre-roll
    from the start of the source, which the seek's flush discards. `reset`, called when that flush
    reaches the pad (`track_timestamp_guard`), ends the pending state and forgets everything before
    it. Measured in the pinned image on `h264-bframes-4s.mp4` over [0.2, 0.7) s, with a guard that
    judged the pre-roll and was never reset: `detect_video_events` refused the clean clip, because
    its pre-roll had opened the window and the seek's first frame then presented earlier; and
    `track_objects`' pre-roll, unthrottled while the seek is pending, had decoded past the end and
    closed the window before the flush, so nothing after the seek was judged at all.
    """

    def __init__(self, start_ns: int, end_ns: int, *, awaiting_seek: bool = False) -> None:
        self._start_ns = start_ns
        self._end_ns = end_ns
        self.reset()
        self._awaiting_seek = awaiting_seek

    def reset(self) -> None:
        self._tracker = FrameTimestampTracker()
        self._awaiting_seek = False
        self._judging = False
        self._closed = False
        self.defect: str | None = None

    def observe(self, pts_ns: int | None, *, discontinuity: bool) -> None:
        if self._awaiting_seek or self._closed or self.defect is not None or pts_ns is None:
            return
        advanced = self._tracker.observe(pts_ns, discontinuity=discontinuity)
        self._judging = self._judging or pts_ns >= self._start_ns
        if self._judging and not advanced:
            self.defect = TIMESTAMP_DISCONTINUITY
        self._closed = pts_ns >= self._end_ns


def track_timestamp_guard(gst: Any, pad: Any, lifecycle: Any, guard: DecodedTimestampGuard) -> None:
    """Probe `guard` onto `pad`, on the streaming thread, registered with the lifecycle.

    For an operation that reads decoded frames after a stage that thins or resamples them, which
    leaves no break for its sink to see: the probe sits where decoded frames enter the chain and the
    pumping thread raises what the guard recorded. It passes every frame on, because a frame dropped
    before a seek's pre-roll leaves the sink with nothing to pre-roll on. It resets the guard on
    `FLUSH_STOP`, which is serialized after every frame decoded before the seek.
    """

    def probe(_pad: Any, info: Any) -> Any:
        if not info.type & gst.PadProbeType.BUFFER:
            event = info.get_event()
            if event is not None and event.type == gst.EventType.FLUSH_STOP:
                guard.reset()
            return gst.PadProbeReturn.OK
        buffer = info.get_buffer()
        if buffer is not None:
            pts = None if buffer.pts == gst.CLOCK_TIME_NONE else int(buffer.pts)
            guard.observe(pts, discontinuity=buffer.has_flags(gst.BufferFlags.DISCONT))
        return gst.PadProbeReturn.OK

    lifecycle.track_probe(pad, pad.add_probe(gst.PadProbeType.BUFFER | gst.PadProbeType.EVENT_FLUSH, probe))


@dataclass(frozen=True)
class StateWaitDiagnostics:
    """The per-operation codes and strings the shared state wait needs to report a failure.

    Every registered code and message stays a property of the operation; only the polling
    mechanics are shared.
    """

    # A class, not merely a callable returning one: `GraphRunner` names it in an `except` clause,
    # and a factory that is not a class raises `TypeError` there instead of reporting the failure.
    # Typed `Any` because the operations' errors do not share a base class, only the constructor
    # (`code`, `message`, `retryable=`) and the three diagnostic attributes set below.
    error_type: type[Any]
    deadline_message: str
    startup_message: str
    missing_stream_code: str
    missing_stream_message: str
    #: Whether a failure the wait diagnosed from a bus message reports the outcome it saw there.
    #: This is the operation's choice and not the helper's: the four end-of-stream-terminated
    #: tools publish no bus outcome for a startup failure and their fault suite pins that, while
    #: `extract_visual_entities` publishes the `"error"` its own wait observed and its integration
    #: suite pins *that*. Neither is wrong — a startup failure ends before the pumping loop, so
    #: there is no outcome the run itself recorded — so the vocabulary stays where the contract is.
    reports_observed_bus_outcome: bool

    def deadline(self) -> Any:
        return self.error_type("DEADLINE_EXCEEDED", self.deadline_message, retryable=True)

    def startup(self) -> Any:
        return self.error_type("MEDIA_CORRUPT", self.startup_message)

    def missing_stream(self) -> Any:
        return self.error_type(self.missing_stream_code, self.missing_stream_message)

    def pipeline_ended(self, observed: str, *, requested_stream_absent: bool) -> Any:
        """The failure for a pipeline that posted a message instead of reaching its state.

        `observed` is what the bus carried — an error, or an end of stream — and it decorates
        the failure only for an operation that reports it, because attaching it universally
        would change what four shipped tools publish for a startup failure.
        """
        failure = self.missing_stream() if requested_stream_absent else self.startup()
        if self.reports_observed_bus_outcome:
            failure.bus_outcome = observed
        return failure


def wait_for_state(  # pylint: disable=too-many-arguments  # keyword-only collaborators, one per dependency
    pipeline,
    gst,
    target_state,
    *,
    deadline_ns: int,
    clock: Callable[[], int],
    check_cancelled: Callable[[], None],
    requested_stream_absent: Callable[[], bool],
    diagnostics: StateWaitDiagnostics,
) -> None:
    """Poll boundedly for the pipeline's actual state, polling the bus during the wait.

    A successful state-change request is not startup — asynchronous transition is the normal
    case. A pipeline that will never reach the target signals an error or end-of-stream
    instead, so a wait that ignored the bus would report a deadline where the real answer is
    a missing stream.

    **The bus is read before a failed state change is reported**, because the two are the
    same event seen twice. An element that will never reach the target posts its error
    first, and the bin aborts the state change *because* of that message — so a wait that
    reported `FAILURE` on sight would name every error route "corrupt" and never reach the
    discrimination below. Measured in the pinned runtime, the error is already queued on the
    pipeline's own bus in the same poll that first observes `FAILURE`, so one non-blocking
    pop is enough and no extra wait is warranted. A `FAILURE` with nothing on the bus keeps
    reporting startup, which is what keeps that report bounded rather than deferred to the
    deadline.
    """
    bus = pipeline.get_bus()
    while True:
        check_cancelled()
        remaining_ns = max(0, deadline_ns - clock())
        if remaining_ns == 0:
            raise diagnostics.deadline()
        state_change, current_state, _ = pipeline.get_state(min(remaining_ns, gst.SECOND // 10))
        if current_state == target_state:
            return
        observed = _pending_bus_outcome(bus, gst)
        if observed is not None:
            raise diagnostics.pipeline_ended(observed, requested_stream_absent=requested_stream_absent())
        if state_change == gst.StateChangeReturn.FAILURE:
            raise diagnostics.startup()


def _pending_bus_outcome(bus, gst) -> str | None:
    """The outcome a message already queued on the bus names, or None when there is none.

    The message itself never leaves this function: the failure raised by the caller travels
    with its frame in a traceback, and a native message references its source element and so
    the pipeline, which would then outlive its own terminal transition.
    """
    message = bus.pop_filtered(gst.MessageType.ERROR | gst.MessageType.EOS)
    if message is None:
        return None
    message_type = message.type
    del message
    return "error" if message_type == gst.MessageType.ERROR else "eos"


def caps_name_starts_with(pad, prefix: str) -> bool:
    caps = pad.get_current_caps() or pad.query_caps(None)
    if caps is None or caps.get_size() == 0:
        return False
    return caps.get_structure(0).get_name().startswith(prefix)


@dataclass
class DemuxStreamLinker:
    """Links the caller's requested stream of one media type off a demuxer's dynamic pads.

    Register the bound `link` method with the lifecycle controller. `linked` is the
    operation's evidence that the requested stream was reached and connected;
    `requested_stream_absent` is the narrower evidence that separates a missing-stream
    failure from a corrupt one.
    """

    gst: Any
    media_prefix: str
    stream_index: int
    downstream_pad: Callable[[], Any]
    matched_pad_count: int = field(default=0, init=False)
    linked: bool = field(default=False, init=False)

    @property
    def requested_stream_absent(self) -> bool:
        """Whether the demuxer exposed this media type but never the requested index.

        `not linked` cannot carry this claim, because corrupt media exposes no pad either:
        measured in the pinned runtime, a header truncation errors from the demuxer with no
        matching pad at all, while requesting index 1 of a one-stream file exposes exactly
        one. Only a matched pad that never reached the requested index is positive evidence
        that the container parsed and the requested stream is not in it — anything else is a
        pipeline that failed for its own reasons and stays a corrupt-media report.
        """
        return 0 < self.matched_pad_count <= self.stream_index

    def link(self, _element, pad) -> None:
        if not caps_name_starts_with(pad, self.media_prefix):
            return
        current_index = self.matched_pad_count
        self.matched_pad_count += 1
        if current_index != self.stream_index:
            return
        if pad.link(self.downstream_pad()) == self.gst.PadLinkReturn.OK:
            self.linked = True


@dataclass(frozen=True)
class RawStreamLinker:
    """Links a decoder's raw output pad of one media type into the conversion chain, once."""

    media_prefix: str
    downstream_pad: Callable[[], Any]

    def link(self, _element, pad) -> None:
        if not caps_name_starts_with(pad, self.media_prefix):
            return
        target = self.downstream_pad()
        if not target.is_linked():
            pad.link(target)
