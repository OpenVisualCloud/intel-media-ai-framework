---
read this when: a call failed and you need to know what to branch on, whether retrying can help, or whether a code you are about to raise exists
owns: the registry of stable P0 failure codes, the `error.category` vocabulary, and the rules for using them
defers to: docs/using/contract-semantics.md for the result envelope and the truth table it enforces
evidence: contract and behaviour tests at each owning boundary, plus the two conformance checks that read this table and `src/` in opposite directions
---
# Failure Code Registry

**A failure code that does not appear in the table below may not be used.** Two checks read this table
and `src/` in opposite directions, so a code with no row and a row with no code both fail. Add the row
first, in the same change as the code that raises it: adding a row is ordinary work, and using a code
without one is what is frozen.

A literal in `src/` that is genuinely not a failure code — a GStreamer state, a sample format, an
inbound wire code — is exempted by name and with a reason in the allowlist those checks read, never
by loosening the pattern that finds it.

## Registry

| Category | Stable P0 codes |
|---|---|
| Source/policy | `SOURCE_UNAVAILABLE`, `SOURCE_NOT_FOUND`, `SOURCE_CHECKSUM_MISMATCH`, `SOURCE_LIMIT_EXCEEDED`, `SOURCE_SET_INCONSISTENT` |
| Media | `UNSUPPORTED_MEDIA`, `NO_VIDEO_STREAM`, `NO_AUDIO_STREAM`, `MEDIA_CORRUPT` |
| Execution/artifact | `CAPACITY_EXCEEDED`, `DEADLINE_EXCEEDED`, `DEADLINE_TOO_SHORT`, `IDEMPOTENCY_CONFLICT`, `ARTIFACT_WRITE_FAILED` |
| Local inference | `MODEL_PROFILE_UNAVAILABLE`, `ANALYSIS_PROFILE_UNSUPPORTED`, `FRAME_NOT_FOUND` |
| Hosted inference | `MODEL_POLICY_DENIED`, `EXTERNAL_RATE_LIMITED`, `EXTERNAL_UNAVAILABLE`, `EXTERNAL_CONTRACT_INVALID`, `NO_SPEECH_DETECTED` |

**A Category label groups codes for the reader; it is not a claim about which tool may raise
one.** `MODEL_PROFILE_UNAVAILABLE` belongs to the local model stage rather than to one tool: it is
raised by the profile resolvers `detect_objects`, `track_objects` (its pose and its
re-identification profile), and `run_frame_ocr` verify against, and by the DL Streamer adapters of `detect_objects`,
`detect_video_events` and `track_objects`
when the inference element cannot be built or its metadata cannot be read. `run_frame_ocr` also raises
it when its recogniser's output disagrees with the profile that declared it: a tensor whose class count
is not the alphabet's, rows that are not probabilities, a region the recogniser returned no output for,
or an output it cannot place back on its region; when the recognition graph will not start; and when
the recogniser posts an error mid-run. That last is the model stage's code rather than `MEDIA_CORRUPT`
because the recognition graph reads no media, only canvases the adapter built after the source decoded
cleanly, so the media is not what failed and re-encoding it would not help; and `MODEL_PROFILE_UNAVAILABLE`
is the registered code for a local model that does not run as its profile declares. Not retryable. `track_objects`
raises it
once more, for a deployment's replacement re-identification weights whose bytes no longer match the
admitted asset: re-verified on every call and refused before any pipeline. It is registered here so no tool grows a
private failure vocabulary.
`FRAME_NOT_FOUND` is not confined to it: the P0 `sample_frames` path raises the same code when a
requested frame target is not reached before the range end, `track_objects` raises it, as
`inference`, when no frame of the source lies inside the requested range, and `run_frame_ocr` raises it,
as `inference`, when the source ends before a frame at or after a requested instant.
`ANALYSIS_PROFILE_UNSUPPORTED` is a tool refusing a profile identifier
or version that is not installed, decided before any model or media work so the refusal carries no
pipeline state. Four kinds of profile arrive under it: `detect_video_events` raises it for an analysis
profile, `detect_objects` for a detection profile, `track_objects` for its pose profile or its
re-identification profile, either one being enough to refuse the call, `run_frame_ocr` for a text
recognition profile, and `caption_image` for a
**prompt** profile — an alias
outside the approved set in `src/media_mcp/inference/prompts.py`, refused before a client is constructed
and therefore before anything is sent. One code covers all four because the caller's mistake and the
remedy are identical: name an installed profile. None of them is caller-supplied data, which is why
a prompt profile belongs here rather than among the codes that describe a payload — a caller names an
alias and never writes prompt text.
`run_frame_ocr` also raises it, `inference` and before the source is opened, for a profile that is
installed and still cannot serve the request: one whose model-proc names no alphabet this tool decodes,
one with no fixed input geometry, one naming a pre-processing backend other than `ie`, the only one
measured to apply a model-proc's input pre-processing, in `digits` mode one whose alphabet lacks a digit, and in `text`
mode
one whose alphabet holds only digits and the space, a digit recogniser whose last class stands for
anything else and would print as a space. The remedy is
the same, a profile that serves the request.
All four `FRAME_NOT_FOUND` uses mean the same thing — the frame the caller asked for does not exist in
the decoded range — which is why one code covers them.

**The hosted-inference codes are raised in `inference/client.py`**, which translates HTTP and transport
outcomes and is the only place in the repository that sees an HTTP status from the endpoint. Four of the
five describe a call that went wrong; `NO_SPEECH_DETECTED` describes one that worked, and the section
below says why it is a code of its own.

**One of them also has a construct site outside that module, deliberately.** `EXTERNAL_CONTRACT_INVALID`
is raised by a service too, for a reply this repository refuses on its own bound rather than on the
endpoint's shape. `transcribe_audio` raises
it for a transcript no response can carry and for a reply that cannot be read as a timeline over the
submitted audio; `caption_image` raises it for a description past its character bound or one that would
push a batch past the aggregate response budget, as **that image's** failure. In each case the endpoint
answered and we will not use the answer, which is the same fact the client reports for a malformed reply —
inventing a second code for "well-formed but unusable" would split one caller decision in two. No other
module may raise any of these five.

Two of the client's rules matter more than the mapping itself:

- **A provider's own error text never reaches a caller.** Forwarding it would move the oracle a caller
  relies on from the stable code into an unstable string, and would leak the provider's vocabulary
  through our contract. Keep provider detail in bounded redacted diagnostics only.
- **`DEADLINE_EXCEEDED`, not `EXTERNAL_UNAVAILABLE`, when our own timeout expired.** A deadline we
  imposed and an endpoint that is down are different facts, and waiting longer helps only one of them.
- **`DEADLINE_TOO_SHORT` before the work, `DEADLINE_EXCEEDED` during it.** `caption_image` and
  `transcribe_audio` predict each call's time from the chosen model's measured speed on this machine. A call
  predicted to need longer than its `timeout_seconds`, or than the server's ceiling, is refused with
  `DEADLINE_TOO_SHORT` before anything is sent, not retryable, and the message says how much work would
  fit: send less, or allow more, under a new idempotency key.

**Four further codes were removed on 2026-08-19 and are gone for good**:
`EXTERNAL_REFERENCE_UNRESOLVABLE`, `EXTERNAL_LIMIT_EXCEEDED`, `EXTERNAL_PERSIST_REJECTED`, and
`EXTERNAL_REGISTRATION_REJECTED`. Each described a shared data plane, package storage, or RAG
registration that this repository does not touch in any form.

`SUMMARY_UNGROUNDED` is the one code still waiting for its construct site. Its rules are written and
tested; it returns with `summarize_video`.

## The `category` Field Is a Separate, Smaller Vocabulary

The Category column above is a grouping. `error.category` is the string a client receives and is told
to rely on, and the two vocabularies do not correspond. `StructuredError.category` is typed as the
`ErrorCategory` `Literal`, so these seven values are the whole vocabulary and an eighth fails
validation rather than reaching a client:

| `error.category` | The stage that failed | Codes that arrive with it |
|---|---|---|
| `source` | source authorization, integrity, or policy | `SOURCE_UNAVAILABLE`, `SOURCE_NOT_FOUND`, `SOURCE_CHECKSUM_MISMATCH`, `SOURCE_LIMIT_EXCEEDED`, `SOURCE_SET_INCONSISTENT` |
| `media` | the admitted media cannot serve the request | `UNSUPPORTED_MEDIA`, `NO_VIDEO_STREAM`, `NO_AUDIO_STREAM`, `MEDIA_CORRUPT`, `FRAME_NOT_FOUND` |
| `execution` | admission, deadline, or replay boundary of the operation itself | `CAPACITY_EXCEEDED`, `DEADLINE_EXCEEDED`, `DEADLINE_TOO_SHORT`, `IDEMPOTENCY_CONFLICT`, and a cancellation with no code |
| `artifact` | the produced bytes could not be persisted | `ARTIFACT_WRITE_FAILED` |
| `inference` | the model stage this server decides for itself: the local inference stage, and a hosted tool's profile refusal taken before any call | `MODEL_PROFILE_UNAVAILABLE`, `ANALYSIS_PROFILE_UNSUPPORTED`, `FRAME_NOT_FOUND`, `MEDIA_CORRUPT`, `DEADLINE_EXCEEDED`, `UNSUPPORTED_MEDIA` |
| `external` | a call to the inference endpoint | every `EXTERNAL_*` code, `MODEL_POLICY_DENIED`, and an endpoint cancellation with no code |
| `curation` | this server's own verdict on a model's output | no code reaches this category today. It is where the restored `SUMMARY_UNGROUNDED` will arrive |

**The category describes the failing stage, not the code**, so the pair is not fixed and a client
must not switch on it as though it were. `FRAME_NOT_FOUND` arrives as `media` from `sample_frames`
and as `inference` from `detect_video_events`, `track_objects` and `run_frame_ocr`; `DEADLINE_EXCEEDED` arrives as
`execution` from every
media tool — `probe_video`, `probe_audio`, `extract_audio`, `sample_frames`, `clip_video` and
`chunk_video` — and from `transcribe_audio`, whose own expired budget is ours rather than the endpoint's,
but as `inference` when the local analysis stage is what ran out of time; `MEDIA_CORRUPT` divides the
same way. `ANALYSIS_PROFILE_UNSUPPORTED` is the sharpest case of all: it arrives as `inference` from
`caption_image`, a tool with no local model at all, because the stage that refused is this server deciding
which prompt it may send rather than the endpoint answering. **Branch on the code. Treat the category as
the coarse routing hint it is.**

Two more things the Category column cannot tell a caller: `CAPACITY_EXCEEDED` and
`ARTIFACT_WRITE_FAILED` share one row here but arrive as `execution` and `artifact`, and a cancelled
operation carries a category with no code at all.

The same holds within one tool, and `detect_objects` is the sharpest case. **Every failure it raises past
the source checks arrives as `inference`, including the one about the image rather than the model**: an
image holding more detections than the bounded result can carry returns `UNSUPPORTED_MEDIA` with
`category="inference"`, because the category names the stage that failed and the stage that ran and
answered was the detector. Read as a statement about the *code*, `media` would look more apt — the stage
answered and it is the image one response cannot describe — and that reading is what the category
deliberately is not. It is refused rather than truncated, for the reason `chunk_video` refuses an
overflowing fragment set: a shortened list reads exactly like a complete one.

`track_objects` follows the same rule, from `pipelines/track_objects.py`. Past the source checks every
failure is `inference`: a range holding no frame (`FRAME_NOT_FOUND`); a range holding more tracklets,
samples, keypoint samples or torso samples than one reply carries, or a reply that serializes past the 1 MiB response
ceiling (`UNSUPPORTED_MEDIA`, refused rather than shortened); a frame width that is not a multiple of 4,
which its detector reads as an empty frame rather than failing (`UNSUPPORTED_MEDIA`); a source its seek
cannot position before the range start without losing frames, and a decoded timeline that breaks inside
the range (both `UNSUPPORTED_MEDIA`, below); and model bytes,
metadata or a replacement re-identification model that cannot be used (`MODEL_PROFILE_UNAVAILABLE`).
None of those is retryable. A bus error mid-run is `MEDIA_CORRUPT`, `inference`, as for every DL Streamer
tool. Its own expired budget is `DEADLINE_EXCEEDED` with `execution`, and the adapter's
bound inside it is the same code with `inference`, as for every local-inference tool.

`run_frame_ocr` divides at the model stage, from `pipelines/run_frame_ocr.py`. What it decides from
discovered metadata before any pipeline exists is `media`: a container, codec, seekability, size or
frame rate outside the envelope, and a region too small to read once converted to pixels or regions
holding more than 64 Mi pixels between them, all `UNSUPPORTED_MEDIA`, plus `NO_VIDEO_STREAM` and
`SOURCE_LIMIT_EXCEEDED` (`source`) as for the other admitting tools. Once the decode and recognition
graphs run, every failure is `inference` under the `detect_objects` rule above: an instant with no frame
at or after it (`FRAME_NOT_FOUND`), a stream whose decoded timestamps break (below) or that a seek
cannot position before an instant without losing frames, and a reply holding more text than it may carry
(`UNSUPPORTED_MEDIA`, refused rather than shortened), and the recogniser failures named under
`MODEL_PROFILE_UNAVAILABLE`, a mid-run error included. A bus error while the decode graph reads the
source stays `MEDIA_CORRUPT`, `inference`. None of those is retryable; its deadlines divide as `track_objects`' do.

**Every tool that seeks by key unit shares one `UNSUPPORTED_MEDIA` refusal**: a source it cannot
position before the requested start, or before a requested instant, without losing the frames there.
The message reads "The source cannot be positioned before the requested start without losing frames."
It happens only on a stream whose presentation runs more than two seconds ahead of its decoding, which
is a B-frame stream reordered further than any measured here. The seek is aimed two seconds early for
exactly that reason. `sample_frames` and a `keyframe` `clip_video` report it as `media`.
`detect_video_events`, for its analysis and for an event's thumbnail, `track_objects` and
`run_frame_ocr` report it as `inference` under the rule above. It is not retryable: the same request
lands the same way. A frame-exact `clip_video` and `extract_audio` never raise it, because neither
seeks by key unit.

**`sample_frames`, `detect_video_events`, `track_objects` and `run_frame_ocr` share one
`UNSUPPORTED_MEDIA` refusal for a broken timeline**: a decoded frame that does not present strictly
after the one before it, or that the decoder flags as discontinuous. A frame-exact `clip_video` also
decodes, and does not raise it. The message reads "The video stream contains a timestamp discontinuity." A B-frame source
with correct timestamps never raises it, because decoded frames present in order. A source whose decoded
frames repeat a timestamp does. `track_objects` and `detect_video_events` read that check ahead of their
own thinning and rate conversion, because both stages hide the break: the first drops a repeated
timestamp as too close to the one before, and the second resamples onto its own grid.

Each tool judges only the frames its answer comes from, so a break among the frames a key-unit seek
decodes before the start refuses none of them:

| Tool | Frames judged | Category |
|---|---|---|
| `sample_frames` | the first frame its seek delivers, then every frame at or after the range start | `media` |
| `run_frame_ocr` | from the first frame at or after the first instant to the frame that answers the last | `inference` |
| `track_objects` | from the first frame at or after the range start to the first at or after its end | `inference` |
| `detect_video_events` | as `track_objects`, in its analysis; an event's thumbnail is not judged | `inference` |

It is not retryable: the same source breaks the same way, and a range that leaves the break out is
the only request that changes the answer.

`transcribe_audio` divides the same way from the other side. Audio it will not send — not a readable WAV,
not mono 16 kHz 16-bit, or a discontinuous artifact it cannot place on a timeline — is `UNSUPPORTED_MEDIA`
with `category="media"`, decided before any call. Everything the call itself produces is `external`
whatever the code says — including a reply whose segments cannot be read as a timeline over the submitted
audio, which arrives as `EXTERNAL_CONTRACT_INVALID` — **with one exception, and it is a deadline.**

`DEADLINE_EXCEEDED` from either hosted tool is always `execution`, never `external`, however the deadline
was reached. Two paths reach it: the operation's own budget expiring, and the transport's per-request bound
expiring first, which is the *usual* case because the operator's default request timeout is shorter than
the tool's own cap. Both are a limit we imposed rather than a fact about the endpoint, and one tool
reporting two categories for one observable event would make `category` unbranchable exactly where a
caller most needs it. `OperationFailure.external_stage` encodes the exception in one place; an endpoint
that is down is a different fact, and it keeps its own `EXTERNAL_UNAVAILABLE`. In `caption_image` a
deadline ends the batch but keeps what was described: each image not reached gets its own retryable
`DEADLINE_EXCEEDED` entry in `data.observations`, still with `category="execution"`, and the envelope is
`partial` — or `error`, with no data, when no image was described in time.

## Rules That Are Not Obvious From the Table

**`SOURCE_SET_INCONSISTENT` is one call, one source.** `detect_objects` takes up to thirty-two frame
artifacts and `caption_image` up to sixty-four, and every one of them must have been published from the
same video. A set spanning two is refused before any model work, non-retryably, because the result
envelope carries exactly one verified source and a detection or a description that cannot be joined to one
asset is not worth returning. The check runs against each artifact's **recorded** provenance rather than
anything the request asserts, so it cannot be talked around. It is a source-policy failure rather than a
media one: every image may be perfectly good, and it is the combination that is refused.
`summarize_video` applies the same one-call-one-source rule through its own code, for the same reason.

**On a `partial` result, the same structured error appears twice over, and only one of the two is
authoritative about which images to retry.** `caption_image` is the only tool that returns `partial`, and
its per-image entries each carry their own error while the envelope carries one. **The envelope's is the
first failed image's code, category and retryability verbatim**, with only the message replaced by the
counts and a pointer to `data.observations`. Three rules were available and this is the one that is both
honest and stable: an aggregate code would have to be invented and no such row exists here, a "worst"
failure needs a severity ranking nobody has agreed, and a most-common one changes which code a caller sees
whenever two counts tie. The first failure in submitted order really happened and is the same one on every
replay. **Read the per-entry errors to decide what to retry**, because one rate-limited image and one
unusable reply beside it are different answers and the envelope can only show the first.

**Cancellation is a status, not a code.** A cancelled operation carries `status="cancelled"`
and a structured error with no code at all. Never add a `CANCELLED` code to make the two
symmetrical.

**A deliberate collapse protects source enumeration.** Missing and unauthorized sources both
return `SOURCE_UNAVAILABLE`. Only a verified caller that owns the workspace may receive
`SOURCE_NOT_FOUND`, and only for a missing path inside that workspace. Do not add a more
precise code to "improve" this — the imprecision is the security property.

**`SOURCE_LIMIT_EXCEEDED` also covers a frame this server produced, and that collapse is
deliberate rather than accidental.** The code has construct sites in every artifact-producing tool,
carrying three meanings: a source whose bytes exceed workspace source policy (twice in
`sources/workspace.py` — the `fstat` check and the streaming check), a discovered source longer than
the [duration limit](contract-semantics.md#media-operating-envelope) of the frozen envelope (one per
artifact-producing service — `sample_frames.py`, `extract_audio.py`, `clip_video.py`,
`chunk_video.py`, checking the bound that `pipelines/envelope.py` owns), and a *sampled JPEG* whose encoded size exceeds
the frame-artifact limit in
that same envelope (`gst_frames.py`). The third meaning is not a source fact — the source was admitted, and the caller's
`interval_ns` and bounds are what
produced the oversized frame — yet it reaches the caller as `SOURCE_LIMIT_EXCEEDED` with
`category="source"`, indistinguishable from the other two.

Unlike the enumeration collapse above, this one buys no security property. It is a compatibility
choice, **decided on 2026-08-18** and recorded here so it stops being an undocumented one, and it is
a **candidate contract change**: emitting an execution/artifact code instead is correct on the
merits, but it is caller-visible on a P0 tool and that branch has no test at any layer today, so it
must arrive with a stubbed-encoder test rather than as a drive-by fix. Until then a caller cannot
tell "your source is too large" from "one frame we produced was too large", and the registry says so
out loud.

**`SUMMARY_UNGROUNDED` will be this server's verdict on a model's own output**, once
`summarize_video` exists. The model call succeeded; our structural citation check rejected the result
because a claim cited nothing, cited evidence that was never submitted, or the summary contained no
claim at all. The code is also raised *before* the call, when the selected evidence spans more than one
source — one summary covers exactly one source, so a mixed-source request is refused rather than sent.
It is non-retryable, because a retry of the same prompt is not a fix, and it never publishes the claim.
Semantic quality and unsupported-claim *thresholds* belong to whoever evaluates the model; this code is
the structural floor beneath them. **The rule and its tests already exist; the code has no construct
site until the tool does.**

**Timeout is distinct from cancellation.** A deadline produces `status="error"` with
`DEADLINE_EXCEEDED` (in `caption_image`, `partial` when some images were described first); a
cancellation produces `status="cancelled"`. A test that cannot tell them apart is not testing either
one.

**Codes describe expected domain failures only.** Malformed JSON-RPC, routing-header mismatch,
unsupported protocol version, tool-schema validation failure, and unverifiable authentication
never reach this registry — they use the protocol error path described in
[Transport](transport.md#streamable-http).

**Every code carries a category, a safe message, and a retryability flag, and nothing else.**
`StructuredError` has exactly those four fields and forbids extras, so **there is no
`retry_after_seconds` on the wire** — this document promised one until 2026-08-26, and the code never
had it. A `Retry-After` header the endpoint supplies is read and kept on the client's own failure
exception, where retry policy can see it; it does not reach a caller. Errors never carry credentials,
provider URLs, private filesystem paths, or caller payloads.

## The Inference Endpoint's Own Failures

**The client owns this translation, and `transcribe_audio` is the first tool to carry it to a caller.**
One module turns transport and HTTP outcomes into the four `EXTERNAL_*` codes named at the top of this
document, and a caller of this server never receives a provider's own error string.

Two consequences of what a real gateway turned out to be, measured 2026-08-25. It is a proxy in front of
separate model services, so **`EXTERNAL_UNAVAILABLE` is routine rather than exceptional** — an advertised
model can be entirely unreachable while the gateway itself answers. It stays retryable, it reports a
normal state of that deployment rather than an incident, and both retry policy and caller guidance are
written for a failure expected to fire; a diagnostic that treats it as a defect on our side wastes an
investigation. **This is the only place that rule is stated** — every other document links here for it.
And a reply carrying no usable content is refused with `EXTERNAL_CONTRACT_INVALID`.

**`NO_SPEECH_DETECTED` is the outcome where nothing went wrong, and no tool surfaces it.** The audio was
valid, the model ran, and there was nothing to hear. It carries its own code because the alternative was
`EXTERNAL_CONTRACT_INVALID` doing double duty for both "the reply was malformed" and "there was no
speech", separable only by a message this document forbids a caller branching on. That distinction is the
client's to make, and it is raised where every other reply judgement is, in `inference/client.py` — but
**`transcribe_audio` catches exactly this code and returns `status="ok"` with an empty transcript and a
warning**, decided 2026-08-26. Silence is a fact worth storing rather than a failure, and an error whose
retry can never succeed is a trap: the same audio will always contain the same silence. So the row stays
registered for the construct site the client owns, and a caller never receives it. That makes it the one
registered code with no reachable path to a caller, which is why it is named here rather than left to be
noticed.

**Silence arrives in three shapes, and the code must not depend on which.** A specification-following
`verbose_json` implementation answers an empty `segments` array; whisper.cpp answers a
`[BLANK_AUDIO]` marker, whose casing and inner spacing vary; and either may answer empty or
whitespace-only text. The gateway is a proxy in front of separate model services, so which of these a
caller meets is a fact about the implementation behind it and not about their recording — a code that
differed between them would be unbranchable in practice. All three are `NO_SPEECH_DETECTED`.

Two neighbours stay `EXTERNAL_CONTRACT_INVALID`, because neither says the audio was silent. A reply with
no `segments` key at all has failed to answer in the shape the request asked for, which is a different
fact from answering "none"; and a reply whose segments cannot be placed in the audio is a broken reply
rather than a silent recording, since the model did transcribe words.

## Where the Surrounding Semantics Live

| Question | Document |
|---|---|
| when a result may carry data, an error, or both | [Tool Contract Semantics](contract-semantics.md#result-and-error-semantics) |
| how `resultType` differs from application `status` | [Tool Contract Semantics](contract-semantics.md#result-and-error-semantics) |
| a worked success and failure envelope | [Your First Tool Call](first-tool-call.md) |
