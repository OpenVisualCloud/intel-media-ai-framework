---
read this when: a call was refused on a limit, or a range, identifier, or status came back other than the one you asked for and you need the rule behind it
owns: every rule a tool call obeys — sources and artifacts, identifiers and idempotency, the media envelope, time, space, the result and error truth table, and what a model-backed result promises
defers to: docs/using/tool-api.md for what one tool takes and returns, docs/using/error-codes.md for what each failure code means
evidence: contract and integration tests enforce every value below at its owning boundary
---
# Tool Contract Semantics

These rules hold across every tool, so [Tool API Reference](tool-api.md) can describe one tool at a
time without restating them. They are deliberately conservative proof-of-concept limits rather than
production defaults, and a value here changes through the contract tests that enforce it — never by
one tool adopting a different default.

Two enforcement points decide when a call fails. Size, checksum, and source type are known to the
resolver and fail before GStreamer opens the source; codec, stream, resolution, frame rate, and
duration are classified during the bounded probe and fail before any artifact, downstream decode, or
model call.

**No tool argument names an identity or a runtime.** Principal, tenant, credentials, policy decisions,
provider URLs, HTTP headers, model URLs, filesystem paths, pipeline text, reducer code, labels, and
event schemas are supplied by configuration or refused outright. A request selects among installed
allowlisted values and passes bounded data; it never names how the work is done.

## Sources and Artifacts

A workspace handle is opaque and unguessable, minted by the trusted runtime with at least 128 bits of
randomness, and carries no path, principal, or tenant data. There are no workspace lifecycle, upload,
or download tools: sources are files placed below the workspace input root ahead of the call and
addressed as `workspace://inputs/<relative-path>`.

**Every `SourceRef` requires the expected lowercase SHA-256 digest.** After authorization the resolver
opens each path component without following symlinks, then copies and hashes the opened regular file,
enforcing the source-size limit while it streams and finalizing a read-only file in private
server-owned staging only once the digest matches. Each request gets its own verified-byte snapshot,
so replacing the workspace path after verification — or mutating its inode through another hard link —
cannot change the bytes GStreamer consumes. A result preserves the caller's workspace URI and reports
`sha256:<digest>` as the stable `source_id`. One operation deadline covers source verification and
copy, model verification where applicable, and native consumption.

Artifacts are atomically finalized below the workspace artifact root and returned as immutable
`workspace://artifacts/<relative-path>` references. Staging paths never appear in a result, a frame set
publishes as one all-or-none batch, and nothing is published until the operation has finished and its
pipeline has torn down — so a cancellation or a failure leaves no partial artifact behind. **An artifact
is output only**: a tool whose input is an artifact takes it through its own explicitly named channel
rather than through `source`, and a caller that needs the same range again calls the tool on the
original input with that range. Artifact bytes are read under the workspace artifact root; MCP never
transfers them.

**Published file and directory modes are set explicitly rather than inherited from the operator's
umask**, so a service mounting this workspace as a different local UID can read what we publish. A
published artifact and its provenance record are `0644` inside `0755` directories from `artifacts/`
downward — never the workspace root and never the mount point — while `.staging` stays owner-only at
`0700`. Nothing published is writable by a non-owner.

Three properties of that rule matter more than the numbers, because each decides what a deployment can
get away with:

- **The mode is attempted, not required.** `chmod` needs ownership, so an `artifacts/` root an operator
  created to work around a container/host UID mismatch, and a mount that refuses `chmod` at all, both
  publish correctly as long as what is already on disk grants read and traverse. A wider mode an
  operator chose passes; a narrower one does not.
- **Where it can neither be set nor found already granted, publication fails non-retryably** with
  `ARTIFACT_WRITE_FAILED`, rather than producing bytes nobody can read. Retrying a misconfigured volume
  spends a caller's budget on nothing, which is why this use of that code, like the artifact conflict
  below, is not retryable.
- **A store the server may not write fails non-retryably too.** A folder of the store that another user
  owns (typically one the Docker daemon created for another container's bind mount, owned by root on a
  rootful daemon) or a read-only mount refuses staging and publication with `ARTIFACT_WRITE_FAILED`,
  `retryable: false`, and a message naming the server's uid but no path. The server logs the folder and
  the errno, and refuses to start when such a folder already sits at the top of the store. A full disk
  keeps the retryable reading, because space can come back.
- **An older tree is repaired opportunistically.** Any publication sets the mode on every directory it
  walks, and republishing an artifact repairs that artifact and its record, so a workspace written under
  an older mode heals as it is used. An artifact that is never republished keeps its old mode, and one
  `chmod -R` closes that out.

**Workspace expiry is planned, not implemented.** The intended rule is that a workspace expires 24
hours after its last completed operation, with a period configurable for tests and local demos, and
that cleanup never crosses a workspace root. None of it exists yet. What does exist is the idempotency
record's own retention, which [Identifiers and Idempotency](#identifiers-and-idempotency) states. This
server also runs as one replica, with
workspace, artifact, operation, and idempotency state all local to it, so nothing here is a
horizontal-scale or recovery claim.

## Identifiers and Idempotency

- `workspace_id` is the opaque handle minted by the trusted workspace provider.
- `operation_id` is an opaque server-minted handle and is reused for an idempotent replay.
- An idempotency record is scoped by verified principal, tenant, workspace, tool contract version, and
  caller-supplied key.
- The effective request is serialized as canonical JSON with sorted keys, UTF-8 encoding, no
  insignificant whitespace, and explicit defaults, then hashed with SHA-256. For `caption_image` and
  `transcribe_audio` that includes the model: an omitted `options.model_profile` is hashed as the
  default's name, so omitting it and naming the default are the same request.
- Concurrent requests with the same scope, key, and request hash share one execution. Reuse with a
  different hash returns `IDEMPOTENCY_CONFLICT` before backend work.
- Completed, failed, timed-out, and cancelled terminal results replay unchanged while the server
  retains their record. A new key creates a new operation. A refusal at the capacity gate is **not** a
  terminal result: nothing ran and the code is retryable, so it abandons the reservation and the same
  key is free to run.
- **A terminal record is retained for a set period after its last use**, meaning its completion or its
  latest replay, and **only a bounded number of terminal records are retained**, the least recently
  used dropped first. [Setup](setup.md#configuration) names both settings and their defaults, and a
  deployment may set either. A record whose operation is still running is never dropped, so a
  concurrent call with the same key always shares that execution. Records live in process memory, so
  a restart drops all of them. On a busy server the record bound, not the period, decides how long a
  record lasts.
- **Once a record is dropped, its key runs again**: the call is a new operation with a new
  `operation_id`, and reuse with different inputs is no longer a conflict. **A clean re-run is not
  promised.** Artifact identifiers derive from the request, so the re-run publishes under the same
  identifiers, and an operation whose artifact bytes are not reproducible from its request may then be
  refused with `ARTIFACT_WRITE_FAILED` because different bytes already sit under those identifiers. That
  refusal is not retryable, and its message names the artifact path, because every retry meets the
  same published bytes. A tool that declares `reproducibility="deterministic"` must never reach it.
- An unexpected programmer or runtime exception is not a terminal result. The owner abandons its
  reservation, wakes current waiters, and lets one retry become the new owner instead of stranding or
  replaying the failed execution.
- Deterministic artifact and observation IDs hash the source ID, tool contract version, canonical
  effective configuration, artifact role, and actual source-time selector. Full SHA-256 digests are
  retained in manifests; display prefixes are not identities.

**`detect_video_events` hashes less than that, and what it hashes is what a caller reproducing an
identifier must implement.** One identity serves both the event and its thumbnail artifact, and it
hashes four things: the source's raw SHA-256 digest — not the `sha256:`-prefixed `source_id` the other
tools hash — the analysis profile id, the profile version, and the frame's actual source timestamp. The
tool contract version and the artifact role are absent, and profile id and version are also what its
`execution.configuration` is composed of, so configuration is covered under a different spelling.
Aligning it would change every event and thumbnail identifier the tool produces; it is left as it
is.

**`extract_audio` hashes more than that, and the extra inputs are what select one piece of a set.**
Alongside the five above it hashes the audio track it was told to take, this piece's own index within
the set, and the *requested* source-time selector beside the actual one — eight inputs in ten canonical
keys. The track is what stops two extractions of one source colliding when they differ only by which
stream they took. The index and the requested selector are what a set needs: without them, two pieces
that happen to measure the same span would collide, and a piece could not be told apart from the
whole-range extraction it was cut from. A caller reproducing one of these identifiers must build all
eight: the five-input recipe above will not reproduce an audio artifact id, and all three additions are
permanent. The piece index is hashed under the key `piece_index`.

**Where a piece's samples stop follows the half-open rule on the sample grid.** A sample whose own
timestamp sits *on* the requested end is outside the range and is not written, so `[500 ms, 1500 ms)`
ends at exactly 1,500,000,000 ns. In the other direction, a requested or discovered end that is
**not** a whole number of samples leaves one sample that opens inside the range and closes after it;
that sample is written, because its timestamp is inside what was asked for, so `actual_source_range.end_ns`
can exceed the requested end by up to one sample. `h264-aac-2s.mp4` is such a source — it declares
2,021,333,333 ns — so this is the ordinary case rather than a corner one. Neither is a tolerance: both
are the half-open rule applied to the sample grid, and `actual_source_range` is where a caller reads
what actually happened.

**A piece follows the source's own timeline sample for sample.** Pieces are placed in source time,
edit lists included, so a track with an encoder delay or one that starts late is cut where the video
has it. Gaps in the source's audio timestamps longer than 2 ms are filled with silence and overlaps
dropped before resampling; shorter differences, such as timestamps rounded to whole milliseconds, are
left alone. Remuxers leave such gaps routinely: every clip yt-dlp merges from YouTube's WebM audio
carries a 1 ms gap. So speech after a gap stays where the video has it, and a piece ends short only
where the audio really ends, including a file cut off inside its media data. Silence a piece holds in
place of missing audio, and overlapping audio it leaves out, are named per piece in `warnings`. A gap
longer than a whole piece is refused with `UNSUPPORTED_MEDIA`, because no piece can carry it.

The normalized audio pad then checks each buffer PTS against the first PTS plus emitted 16 kHz sample
durations. A 62,500 ns tolerance, one output sample period, admits integer timestamp quantization; a
larger jump or a missing PTS returns `UNSUPPORTED_MEDIA` before artifact finalization rather than
claiming one continuous source range.

## Media Operating Envelope

| Limit | Value |
|---|---|
| Source | finite, seekable `workspace://` file with required SHA-256 |
| Container/codecs | **Admitted on**: ISO BMFF/QuickTime container and H.264 video, refused by `sample_frames`, `clip_video`, `chunk_video`, `extract_audio` and `run_frame_ocr` before any pipeline is built. **Tested on**: 8-bit 4:2:0 with AAC-LC audio. Bit depth, chroma subsampling and the exact audio profile are *not* admitted on — see below |
| Video | one selected stream, at most 1920x1080 and 60 frames/s |
| Audio | one selected mono or stereo MPEG audio stream, 8-48 kHz. The check requires an MPEG audio codec and nothing narrower, so an MP3 or HE-AAC track inside the container is admitted alongside the AAC-LC this is tested on |
| Source size/duration | at most 15 minutes; at most 2 GiB |
| Curation chunks | five-minute requested duration by default, treated as a **maximum** quantized to the source's own access points — routinely shorter, and longer only where a single group of pictures exceeds it; no overlap and no gap; independently decodable **video-only** H.264 MP4, remuxed with no encoder; shorter final range. A chunk carries no audio track, as a clip does not |
| Frame sampling | explicit half-open range, `interval` or `keyframe` selection, maximum 128 frames |
| Sampling coverage claim | continuously visible for longer than the caller's interval plus one decoded-frame gap, when adjacent decoded frame PTS gaps are at most 1 second — more than 31 seconds at a 30-second interval (assumption, not yet measured) |
| Frame artifact | JPEG, aspect ratio preserved, no upscale, at most 1280x720 and 2 MiB |
| Frame encoder | libjpeg through OpenCV, quality 85, with a partial edge block padded from the picture's own last column, so a frame's bytes depend on its pixels alone. `jpegenc` encodes bytes past the right edge at widths that are not a multiple of 16. Frames are converted to full-range BGR first, so video black (16 in limited-range video) is black (0) in the JPEG; `jpegenc` wrote the limited-range samples as they were, which decodes as a dark grey. Only the frames a selection keeps are converted and encoded. The configuration identity `jpeg-q85-bounded-source-pts-edge-padded-finite-video-poc-v2` is hashed into every frame artifact ID, so changing the encoder or its quality changes every artifact ID and checksum a caller may have recorded |
| Video encoder | `openh264enc`, the pinned runtime's only H.264 encoder, with no B-frame control, so any re-encoded video output is I- and P-frames only |
| Clip | one video stream, video-only H.264 MP4, no audio track; `keyframe` start alignment by default and `exact` on request. A re-encoded clip targets the **source's own reported bitrate**, never a fixed figure, and a source reporting none is refused rather than encoded at a default; no start-drift tolerance is frozen |
| Extracted audio | RIFF/WAVE, signed 16-bit little-endian PCM, mono, 16 kHz. The `artifacts` list *is* the piece set, in source order, so no per-piece record is published: three numbers give the geometry and each artifact's own recorded range gives its placement. Pieces have **one uniform length and one uniform overlap**, every piece covering exactly `piece_duration_ns` except the last, which stops at the end of the extracted range. The only bound on `overlap_ns` is that it may not exceed half a piece: it exists to catch a **word** landing on a cut and to tell an empty reply apart from a dropped one, not to de-duplicate by segment time, which the hosted route cannot support. Omitting `piece_duration_ns` returns the whole extracted range as a single piece; naming one splits the range, and **at most 256 pieces** reach one reply, so a length needing more over the range asked for is refused with `UNSUPPORTED_MEDIA` naming the smallest length that fits. A trailing piece that would not end after the piece before it is dropped rather than published, because it covers nothing the set does not already reach. Publication is one transaction: a set arrives whole or not at all |
| Structured response | a 1 MiB serialized-JSON **budget**, honoured by deriving other bounds from it — the 128-chunk ceiling, the 256-piece audio ceiling, the transcript and caption budgets that charge each item *serialized*, and `track_objects`' 8-second range, derived from the worst bytes per second of tracks. Only `track_objects` also measures its own reply, and refuses one past the budget with `UNSUPPORTED_MEDIA` rather than shortening it; for every other tool the budget is not a check, and no failure code exists for an oversized response. Media never travels inside a result, so there are no inline media bytes and no base64 fields |
| Deadlines | probe 30 seconds; media operation 300 seconds; local detection 120 seconds; frame OCR 120 seconds; and for the two hosted tools, `transcribe_audio` and `caption_image`, a deadline **computed per call** from the chosen model's measured speed on this machine (three times the predicted time plus 10 seconds, at least 30 and at most 3600, each figure settable by the operator), with 3600 seconds the most a caller may ask for. Every other contract sets `default == le`, so its figure is the default *and* the most a caller may ask for: `timeout_seconds` can only be lowered. A hosted call whose predicted time exceeds the caller's `timeout_seconds` is refused with `DEADLINE_TOO_SHORT` before any work |
| Process concurrency | one active GStreamer pipeline **by default, set per deployment**, and one active provider call **per hosted capability**. [Concurrency and What a Second Call Meets](#concurrency-and-what-a-second-call-meets) states the rule |

**Five tools admit, and the rest admit nothing.** `sample_frames`, `clip_video`, `chunk_video`,
`extract_audio` and `run_frame_ocr` each check the same five things before building a pipeline:
container, video codec, duration, dimensions, and frame rate. **No other tool checks any of them.** `probe_video` and
`probe_audio` deliberately do not, because they are the tools that report *why* a source is
unsupported; `detect_video_events` and `detect_objects` do not either, so a source outside this
envelope reaches them and runs until its deadline.

The 2 GiB size ceiling is different: it belongs to the source resolver, so it applies to every tool
that takes a source. An integrator who wires the resolver from this profile gets this figure rather than
one of their own, and a caller with a narrower budget still injects one. It is enforced twice while the
verified snapshot is staged — once against the size the source reports and once against the running
total copied — so a source that grows during the copy is refused with `SOURCE_LIMIT_EXCEEDED` instead
of being partially admitted.

**Every bound above is a check in the service rather than a limit of the runtime**, which matters
because the runtime is wider than the envelope. `qtdemux` demuxes only the ISO BMFF family and
`h264parse` parses only H.264, so the graphs that pin those two elements — chunking, clipping by copy,
and `keyframe` sampling — could not accept anything else. `extract_audio` and `interval` sampling decode
through `decodebin3` instead, which handles whatever the runtime handles, and `extract_audio` refuses on
a video codec whose stream its graph never opens. Widening any of these is a decision, not a runtime
obstacle. One bound is derived rather than chosen: each chunk record carries an artifact reference, so
the 1 MiB response budget is what bounds the count at 128.

**8-bit 4:2:0 is what the encoder can write, and nothing admits on it.** `openh264enc` is the only
H.264 encoder in the pinned runtime, and its output profile is negotiated through caps over
`{constrained-baseline, baseline, main, constrained-high, high}`, every one of which is 8-bit 4:2:0;
the frame path converts to 8-bit BGR before the JPEG encoder. **No check looks at bit depth or chroma
subsampling**, so a 10-bit or 4:2:2 H.264 source in an ISO BMFF container is admitted, and what happens
next depends on whether the tool decodes at all:

- `chunk_video`, and `clip_video` at its default `keyframe` alignment, **decode nothing** — they hand
  compressed access units to a muxer, and no element in either graph inspects the pixel format. Both
  succeed, and publish an artifact outside the tested set above.
- `sample_frames`, `extract_audio`, and `clip_video` at `exact` alignment decode, and `clip_video` then
  re-encodes. A failure there is likely rather than certain: no committed fixture is 10-bit or 4:2:2, so
  the outcome is reasoned from the element inventory rather than measured.

Adding the missing admission is a **planned** correction, not current behavior.

`probe_video` reports every discovered stream and its explicit nullable pixel-aspect-ratio numerator
and denominator. `sample_frames` currently accepts only video stream index zero; nonzero indices
return `UNSUPPORTED_MEDIA` until deterministic multi-stream demux selection is proven. GStreamer
frame-rate caps of `0/1` are reported as `variable_frame_rate=true` with both nominal frame-rate
fields unset; fixed-rate streams report `variable_frame_rate=false` and retain the caps numerator and
denominator. Sampling rejects unknown PAR and converts known non-square PAR to bounded square-pixel
JPEG dimensions using display aspect ratio without increasing either coded dimension.

### Concurrency and What a Second Call Meets

**How many GStreamer pipelines run at once is a property of the process, not of a tool.** Every tool
that opens a native pipeline is admitted through one shared boundary, which holds **one slot by
default**. A deployment sets the slot count with `MEDIA_MCP_MEDIA_CAPACITY` (see
[Setup](setup.md#configuration)): a server with one caller that runs several lanes on purpose may raise
it, and a server shared by independent clients keeps one, because a slot one client takes is a slot
another is refused. The count is fixed at startup and no call can change it. One admission covers one
*operation*, which is why a keyframe-aligned clip may run its access-point pass and its copying pass
under a single slot: they are sequential, and the first pipeline reaches `NULL` before the second is
built. The accepted
cost is that a probe may serialize behind a long media operation. Same-key waiters share their
idempotency owner's admission rather than acquiring a second one, and excess distinct operations fail
before backend work with retryable `CAPACITY_EXCEEDED`; there is no queue.

**The provider bound is one call per hosted capability, not one across all of them.** A hosted-model
tool builds no pipeline, so it holds a bound of its own rather than the media gate: `transcribe_audio`
admits one transcription and `caption_image` one batch. Each model therefore sees at most one call
from this process at a time, the total stays bounded and countable — one per registered hosted
capability — and both refusals carry retryable `CAPACITY_EXCEEDED`.

### Frame Selection

**Frame sampling has two selection modes, and each reports which one ran.** In `interval` mode it uses
target times `start + n * interval`: for each target strictly before the requested end, it selects the
first decoded frame whose source PTS is at or after the target, stopping at `max_frames`, and the
result records target and actual PTS. In `keyframe` mode it selects by position in the stream instead
— one image per codec access point inside the range — so no instant was requested, `target_pts_ns` and
the echoed `interval_ns` are null, and how many frames come back is a property of the source rather
than of the request. Neither mode claims scene or representative-frame coverage.

**Because a keyframe count is unknowable before the run, that mode reports whether its list is a
prefix.** `truncated` is true when the range held more access points than `max_frames` returned. An
interval caller can derive the same fact from the range and the interval, so the field exists for the
mode that cannot.

**The sampling interval has no default: it is required in `interval` mode and refused in `keyframe`
mode.** There is no system-level sampling cadence, so the coverage claim above is a property of the
interval the caller chose and never of this server. A mode that names no instants cannot use an
interval, and accepting one it ignored would let a caller believe the interval shaped a selection that
never consulted it.

**When several targets resolve to one decoded frame, each satisfied target still publishes its own
artifact.** This is an `interval`-mode rule throughout; `keyframe` mode names no targets, so it cannot
produce the collision. Duplicates arise whenever the interval is shorter than a decoded frame's
duration, because a target is satisfied by the first decoded frame whose presentation timestamp is
**at or after** it — so targets falling in the gap between two decoded frames all select the later one.
Thirty-two targets one nanosecond apart on a 30 fps source publish 32 artifacts, of which the target at
`0` selects the frame at PTS `0` and the remaining 31 all select the frame at PTS `33333333`. Identical
bytes therefore carry an identical `sha256`, but a run's artifacts are not all identical: they group by
selected frame, one group per decoded frame any target reached. Their `frame_id`s are distinct
regardless, because the deterministic artifact ID hashes the target PTS alongside the actual PTS — each
record stays addressable by the target it answers, and every target PTS in a result is unique. **A
count is therefore a count of satisfied targets, never of distinct decoded frames.**

**In `keyframe` mode the target PTS is null, and uniqueness comes from the actual PTS instead.** The
identity hashes both, so a null target is one of the two values rather than a missing one, and one
access point yields one frame — the selection cannot ask for the same instant twice, and the adapter
refuses to bind one timestamp to two access units rather than reporting a delta unit as an access
point. The identity is otherwise the same: source ID, tool contract version, configuration, artifact
role, stream index, and the two timestamps. A caller reproducing an ID must therefore treat a null
target as part of the hashed identity.

The one-second gap bound in the sampling coverage claim is an unvalidated assumption. Until actual
adjacent decoded-frame PTS gaps are measured, no result may present that coverage claim as proven.

### Chunk Coverage

**Curation chunks are remuxed, not re-encoded**, so nothing is lossy. The trade a caller receives is
caller-visible boundaries: the requested chunk duration is a **maximum** that the source's own access
points quantize, so a chunk holds as many whole groups of pictures as fit inside it and is routinely
shorter than the request. It holds one group regardless, so a source whose groups are longer than the
request produces chunks longer than it — the only case that exceeds the figure. Either way the boundary
that lands is reported rather than the one asked for, so size a downstream buffer from the result and
never from the request.

Requested ranges still cover the selected source interval once with no overlap, and a result reports
the actual emitted boundaries with their source-time mapping; output granularity must not create a
source-time gap or duplicate source evidence between adjacent chunks. `chunk_video` enforces all three
rather than promising them — its result model rejects a chunk set that does not meet exactly, and a
source whose timeline cannot be covered once is refused.

## Time Semantics

- **Media time is integer nanoseconds**, and a **time range is half-open**: `[start_ns, end_ns)`.
- A point frame observation carries its exact PTS and may use a separate frame-duration value when
  known.
- `source_pts` preserves the timestamp reported on the selected source stream.
- `normalized` time subtracts the earliest valid selected-stream timeline origin and never overwrites
  source PTS.
- Unknown values are `null`, never zero. Estimated values are marked with their basis.
- Every discontinuity increments a sequence and records a reason; times from different sequences are
  not silently treated as continuous.
- **Requested and actual are separate fields**, so both extraction and sampling ranges are returned.
  Audio sample boundaries are reported from emitted 16 kHz samples; codec delay or seek rounding is
  therefore visible rather than hidden by a tolerance-only contract.
- **A sampling result's actual range never ends past the requested one.** A sampled frame's actual end
  is `min(requested end, its source PTS + its frame duration)`, and a sampling result's actual end is
  the largest of those, so the last frame's duration cannot push the reported range past the half-open
  bound the caller asked for. A caller may treat a sampled range's reported end as contained in the
  requested one and read an earlier one as coverage information.
- **`clip_video` is the exception, at both boundaries, because its actual range describes the bytes it
  wrote.** A clip's `actual_source_range` is the presentation extent of the access units the file
  contains — the least start and the greatest `PTS + duration` among them — and it is **not clamped to
  the request**, so a caller must not read it as contained in the requested range. A clamped end would
  be the worse answer: it names a moment the file itself outlasts, so a caller trusting it stops before
  the end of what it was given. Three causes, all reported by the two ranges the result carries side by
  side:
  - *Backwards at the start, in `keyframe` alignment only.* Copying compressed video can only begin at
    a codec access point, so the actual start is the access point at or before the request and the
    signed `start_drift_ns` states it. `start_alignment="exact"` is the caller's remedy when the start
    must be the requested nanosecond. **No backward-drift tolerance is enforced**: the drift is
    reported, never a failure.
  - *Outward at the end by the final frame's own duration, in either alignment.* The frame presenting
    just inside the requested end belongs in the clip and then occupies its duration past it.
  - *Outward at the end by up to one group of pictures, in `keyframe` alignment on a source whose
    buffers arrive in decode order.* A B-frame stream cannot end mid-group without dropping a reference
    the following frames need, so the copy closes at the next access point at or after the requested
    end. `exact` alignment gates decoded frames and never extends this way.

  The range is source time as the source stamped it, while the written container re-quantizes sample
  durations into its own timescale — measured at 100 µs for the pinned muxer — so a clip's own duration
  equals this range only to that resolution, and never by more than one tick. A clip's
  `actual_source_range` also carries a measured `discontinuity`, detected from the buffer flag and from
  decode timestamps that do not advance — never assumed, and never inferred from the presentation
  timestamps a reordered source runs backwards by design.

## Spatial Semantics

Normalized boxes use coordinates in the inclusive range `[0, 1]`. They require `x_min <= x_max` and
`y_min <= y_max`. Equality is valid on either axis, so zero-width, zero-height, and point boxes remain
representable.

## Result and Error Semantics

Application `status` and the MCP `resultType` are separate vocabularies: `complete` is a `resultType`
value and is not a valid application `status`. No tool here returns an `InputRequiredResult`, so a
handled tool call returns `resultType="complete"` even when its structured application result is
`error` or `cancelled`.

Every result envelope enforces one common status/data/error truth table:

- `ok` requires typed data and forbids a structured error;
- `partial` requires usable typed data and a structured error describing the incomplete outcome;
- `cancelled` and `error` require a structured error and forbid data.

Source, evidence, model, and pipeline lineage remain optional independently of this table, because the
available lineage depends on the failure phase. Warnings and metrics likewise do not determine
application status. Before pipeline creation, bus outcome, final state, and pipeline lineage are null.
A typed native timeout or cancellation boundary preserves the observed bus outcome and final `NULL`
state after a pipeline was created.

Which path a failure takes:

- malformed JSON-RPC, protocol or header mismatch, unsupported protocol version, and tool schema
  validation use the protocol-defined error path;
- expected source, policy, media, provider, capacity, deadline, and idempotency failures use a typed
  tool result with `status="error"`, MCP tool error indication, and one stable structured error;
- cancellation records a terminal result carrying `status="cancelled"` and then re-raises the caller's
  cancellation, so a live request ends as a cancellation rather than delivering that payload; the
  recorded result is what idempotent replay returns;
- timeout uses `status="error"` and code `DEADLINE_EXCEEDED`, distinct from cancellation;
- `partial` means a documented usable subset exists and identifies every incomplete item. A
  single-artifact operation never publishes a partial file as complete.

**One tool produces `partial`, and it is `caption_image`.** The rule above is met rather than waived:
`data.observations` carries one entry per submitted image, in submitted order and always the full
submitted length, and a failed entry is *present* with `status="error"`, its own structured error, and
its own frame artifact — so the usable subset is documented and every incomplete item is identified by
position. Omitting a failed entry would shift every later index, which is why the identification is
structural rather than a list of ids. Proved by
`tests/unit/test_caption_batch.py::test_one_rate_limited_image_still_returns_the_descriptions_that_worked`.
Every other tool is all-or-nothing, and a client may not read that as permission to drop `partial` from
its handling.

**`partial` rescues per-item failures only, never a batch that ran out of time.** `cancelled` and
`error` both forbid data in the table above, so an expired deadline or a caller's cancellation discards
descriptions that were already produced and paid for. That is the real bound on how large a batch is
worth submitting, and it is why the advice beside `caption_image`'s 64-image ceiling is to batch in the
tens. A partial result is also **not** an MCP error: the call was handled, and what failed is inside
the payload.

Which codes exist, and why some deliberately collapse together, is owned by the
[Failure Code Registry](error-codes.md).

## Model-Backed Results

Bigger models are hosted by another team behind one OpenAI-compatible endpoint. **This repository
selects no model, hosts none, and evaluates none.** A tool that needs that endpoint is registered only
where it is configured, so a deployment's tool list is narrower than the catalog when it is not. Every
result records the model and prompt-profile versions in lineage, so a later change to either is visible
in the output rather than silent.

Four rules bind those results:

- A transcript's segment times are **artifact-relative on the wire and source-relative in our result**,
  converted using the audio artifact's own source-range offset. A segment still outside the submitted
  audio after that conversion is refused rather than turned into false evidence.
- A visual observation cites the **exact submitted artifact and source PTS** it came from, and its
  reproducibility is `model_bound` — never deterministic.
- Neither result may carry **inline media**, and an error result carries frame context only after
  strict validation, using null context where the submitted artifact was itself invalid — so a typed
  error stays serializable without echoing malformed input.
- **No tool decides a source's data classification today, and none claims to.** Refusing restricted
  media before a client exists is a frozen requirement that nothing implements yet. What *is* built is
  the ordering it protects: `caption_image` resolves its prompt profile and verifies its artifacts
  before a client is constructed, so an unapproved profile is refused with no request sent.
