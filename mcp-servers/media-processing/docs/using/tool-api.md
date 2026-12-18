---
read this when: you are choosing which tool to call or filling in its arguments, or a field in a reply is not self-explanatory
owns: what each implemented tool is for, what you must pass it, what it gives back, and how it can fail, in terms a newcomer can follow
defers to: the request and result schemas this server advertises over MCP for exact field-level types, which cannot go stale; docs/using/contract-semantics.md for the frozen limits and the time and result semantics; docs/using/error-codes.md for what each failure code means; docs/using/first-tool-call.md for one worked exchange; docs/using/transport.md for the protocol revision and transport behavior
evidence: every statement below is read from the contract models under src/media_mcp/contracts/, the services under src/media_mcp/pipelines/, and the registrations in src/media_mcp/mcp/server.py
---
# Tool API Reference

This server gives an MCP client a set of tools that answer questions about a video and cut new media
out of it. You hand a tool a video you already have, and it hands back JSON, sometimes with a new file
alongside.

This page is for someone who has not called it before. Each term is explained where it first appears.
Read the six ideas below once, and the rest of the page follows.

## What You Can Ask For

| Tool | What you get |
|---|---|
| [`list_workspace_inputs`](#list_workspace_inputs) | What you may point the other tools at, ready to paste into `source` |
| [`probe_video`](#probe_video) | What is inside a video: how long, what size, which streams |
| [`probe_audio`](#probe_audio) | The same, for a standalone audio file |
| [`extract_audio`](#extract_audio) | The audio as a WAV file, ready for speech tools |
| [`sample_frames`](#sample_frames) | Still JPEG images taken at times you choose |
| [`clip_video`](#clip_video) | One time range cut out as a playable MP4 |
| [`chunk_video`](#chunk_video) | The whole video split into playable MP4 pieces |
| [`transcribe_audio`](#transcribe_audio) | Speech in a WAV you already published, as text on the video's timeline |
| [`caption_image`](#caption_image) | Descriptions of frames or crops you already published, up to 64 per call |
| [`detect_video_events`](#detect_video_events) | Moments a pre-installed model was built to spot |
| [`detect_objects`](#detect_objects) | Objects a model sees in frames you already published |
| [`run_frame_ocr`](#run_frame_ocr) | The text in regions you name, at instants you name, of a video |
| [`track_objects`](#track_objects) | Where each person is, frame by frame, through up to 8 seconds of a video |

**The last six involve a model, so nobody has measured how good their answers are.** Do not put a
number on their accuracy. `detect_video_events` is `experimental`; `transcribe_audio`, `caption_image`
and `detect_objects` are `implemented` mechanically, and `run_frame_ocr` and `track_objects` are
`in-progress`, which says the machinery works and nothing more. The two hosted ones deserve one extra
sentence: every check behind `transcribe_audio` and `caption_image` runs against a faked HTTP transport,
so no automated test has ever seen the real service answer either of them.

Nothing else is here. There is no upload, no download, no search, no database, and no single call that
chains several of these — composing them is the caller's job.

**You may not see all thirteen.** A tool appears only when the server was started with what it needs, so
ask your client for the tool list and believe it. `list_workspace_inputs` and the six deterministic
media tools are always there. The six model-backed ones each have their own condition:
`detect_objects` needs a model cache configured, `run_frame_ocr` one holding a text recognition
profile, and `track_objects` one holding a pose profile and a re-identification profile;
`detect_video_events` needs somebody to
install an analysis profile, and the plain `python -m media_mcp` server installs none, so it does not
offer that tool at all — [Installing an Analysis Profile](analysis-profiles.md) is how that changes;
`caption_image` needs an inference endpoint — a base URL and a vision model,
which the configuration boundary requires together; and `transcribe_audio` needs that endpoint to serve a
**speech** model as well, so a deployment pointed at a gateway that serves only vision offers descriptions
and no transcription. Where the operator deployed several speech or vision models, both tools take
`options.model_profile` to choose one by name; each tool's description lists the names, and the
`media://inference/profiles` resource lists them with the model each resolves to. Leaving it out uses the
first, and the result's `execution.model_profile` and `execution.model` always say which answered.

## Six Ideas You Need First

**A workspace is the one folder the server may touch.** One server serves exactly one workspace, and it
addresses that one without being told, so **you normally leave `workspace_id` out.** It has an
identifier — a long random string, minted when the server starts — and passing it is worth doing only
when you want a call refused if the server has since been restarted onto a different workspace. A value
that disagrees fails; an absent one is correct.

**You point at a file, you never upload it.** Somebody has to place the video in the workspace's
`inputs` folder first. You then name it as `workspace://inputs/my-video.mp4`. A filesystem path or an
`https://` URL is refused. Who places the file in a real deployment is still an open question between
teams, and it is the thing most likely to block an integration.

**Every request carries the file's SHA-256 checksum, and you get it from the server.** A checksum is a
fingerprint of the exact bytes. The server verifies it before reading a single frame, then works from
its own private copy, so you are asking about *those bytes* and swapping the file mid-call cannot change
the answer. Call [`list_workspace_inputs`](#list_workspace_inputs) first and copy the `uri` and
`expected_sha256` it gives you straight through. Do not compute one yourself — an invented checksum is
refused, and copying is the only path that both works and means anything.

**New media comes back as a reference, not as bytes.** When a tool produces a file, the reply carries an
*artifact reference*: a `workspace://artifacts/...` address, the size, the checksum, and which part of
the original it covers. You read the bytes from the workspace yourself. An artifact is output only, so
you cannot feed one back in as another call's source.

**An idempotency key is a name you invent for one attempt.** Every tool that can write a file needs one —
seven of the eleven, including `transcribe_audio`, which needs one whether or not you ask it for a sidecar.
`caption_image` writes nothing and still takes one, because a batch of model calls costs real money and a
retry must not pay twice; **one key covers the whole batch**, so retrying with it repeats every image and
resubmitting only the failed ones is a different request that needs a new key.
Suppose you ask for a clip, the connection drops, and you never see the reply. Retry with the same key
and the same arguments, and the server returns the recorded result of the first attempt instead of doing
the work twice. Keep the key but change the arguments and it refuses, because that key already means
something else. Any string of 1 to 256 characters works, and a UUID is a fine choice. The read-only
tools take no key, because repeating a read costs nothing.

**Every reply has the same shape.** You always get a `status`, and then either the answer or the error:

| `status` | What it means |
|---|---|
| `ok` | It worked. `data` holds the answer and `error` is null |
| `error` | It failed. `error` holds a code and `data` is null |
| `cancelled` | Something stopped it. `error` is present and carries no code |
| `partial` | Some of it worked. `data` and `error` are **both** present, and only `caption_image` returns it |

Three traps live here. MCP has its own `resultType`, which reads `complete` whenever the call was handled,
*including when the media operation failed*, so read `status` for the outcome. Every reply also
carries `operation_id`, `execution` and `metrics` blocks describing what ran, which are for your logs
rather than your logic. And **a `partial` is a handled call, not an MCP error**: a client that branches on
the error flag alone throws away the descriptions it paid for, so branch on `status` and then read each
entry's own status.

## Time Is in Nanoseconds

Every timestamp and duration here is a whole number of nanoseconds. One second is `1000000000`. No
contract uses floating-point seconds, because a float cannot hold an exact frame boundary and
everything in this system is addressed by exact time.

A time range looks like this, and covers `start_ns` up to but not including `end_ns`:

```json
{ "time_domain": "source", "start_ns": 0, "end_ns": 5000000000 }
```

**You often get back a different range than you asked for, and that is information rather than a
mistake.** Compressed video can only be cut at certain points, so a tool reports
`requested_source_range` beside `actual_source_range` and never quietly rounds one into the other.
Compare the two.

## The Server Runs a Fixed Number of Media Jobs at Once

A server process runs one video operation at a time unless its operator configured more slots;
[Contract Semantics](contract-semantics.md#concurrency-and-what-a-second-call-meets) owns the rule. A
call arriving while every slot is busy is refused at
once with `CAPACITY_EXCEEDED`, which is marked retryable. Nothing waits in a queue, so retrying is your
job — and you may retry under the **same** idempotency key, because a refusal at the gate is not a
terminal result and nothing was recorded against the key.

`transcribe_audio` and `caption_image` are bounded the same way and separately: neither opens a video
pipeline, so each holds a limit of one *hosted call of its own kind* rather than the video slot. A
transcription, a caption batch, and a video operation may therefore all run at the same time, while two
transcriptions or two batches may not, and the refusal a caller sees is the same code with the same retry
advice.

Four tools send MCP progress notifications on your request while they work: `extract_audio`,
`sample_frames`, `clip_video` and `chunk_video`.

## The Tools

**Everything between the two markers below is generated** by `make export-schemas`, from the schemas a
running server advertises. Do not edit it by hand — a contract test fails when it drifts from the code.
Each field's description is the one in the contract model, which means it is also the description every
client and every calling model receives, so a gap here is a gap in the schema rather than in this page.

Unknown fields are rejected rather than ignored, so a typo fails loudly instead of silently changing
what you get. `execution.timeout_seconds` is capped at 30 for the two probes, 120 for `detect_objects` and
`run_frame_ocr`, and 300 for the rest of the media tools. `transcribe_audio` and `caption_image` are the exception:
**leave it out** and the server computes the deadline from how fast the chosen model has been on this machine for
this much work; give one, at most 3600, and a call predicted not to fit it is refused with `DEADLINE_TOO_SHORT`
saying how much would.

**The block can describe a tool your own server does not advertise.** It is generated against a server
configured with everything, including a placeholder inference endpoint, so `transcribe_audio` and
`caption_image` appear below whether or not your deployment offers them. Your client's `tools/list` is the
authority on what you can call; this page is the authority on what a call means.

<!-- START GENERATED TOOL REFERENCE -->

### Arguments Every Media Tool Takes

Described once here rather than repeated in every section below. A tool's own section lists only
what is specific to it.

- `workspace_id`: Optional, and normally omitted: this server serves exactly one workspace and
  addresses that one when the field is absent. Supply it only to have the call refused if the server
  has since been restarted onto a different workspace — a value that does not match is reported as
  SOURCE_UNAVAILABLE, the same code as a source that cannot be read. (string | null, optional,
  default `null`)

### The Result Envelope

Every tool wraps its answer in these. A tool's own section lists what it puts in `data` — the answer
itself — plus anything else only it returns.

- `status`: The outcome. ok carries data and no error; error carries an error and no data; cancelled
  carries an error with no code; partial carries data and an error together, and caption_image is
  the only tool that returns it, because every other tool here is all-or-nothing. Read this rather
  than MCP's own resultType, which reports the call as handled even when the media operation inside
  it failed. ("ok" | "partial" | "cancelled" | "error", required)
- `operation_id`: Identifier for this one run, for correlating your logs with the server's. Not an
  idempotency key, and not a handle to poll: the call is finished when it returns. (string,
  required)
- `warnings`: Notes about a result that still succeeded — something adjusted, or a boundary that
  moved. Diagnostic text for a human, never a code to branch on. (string[], optional)
- `metrics.elapsed_ns`: Wall-clock time the operation took, in nanoseconds. (integer, required)
- `error`: Why the call failed, or null when it did not. Branch on error.code. (object | null,
  optional, default `null`)
- `error.code`: The failure code to branch on, from the closed registry this server publishes. Null
  only when the operation was cancelled, which is an outcome rather than a failure. (string | null,
  required)
- `error.category`: Which stage failed. A rough hint only: the same code arrives with different
  categories from different tools, so never branch on this instead of on code. ("source" | "media" |
  "execution" | "artifact" | "inference" | "external" | "curation", required)
- `error.message`: A human-readable explanation, safe to show a user. It never contains a host path,
  a credential, or a provider's own error text. (string, required)
- `error.retryable`: Whether repeating the identical call could succeed. True for a capacity refusal
  or an expired deadline; false for anything about the source or the request, where a retry will
  fail the same way. (boolean, required)
- `source`: Which bytes this answer is about, as verified rather than as requested. Null when the
  call failed before the source was read. (object | null, required)
- `source.uri`: The source this result describes, as `workspace://inputs/<name>`. (string, required)
- `source.source_id`: Opaque, stable handle for these exact bytes. **This is the key to correlate
  results across tools**: audio, frames and clips taken from one source all report the same value,
  and it changes when the bytes change. (string, required)
- `source.sha256`: The checksum the server verified before reading any media, echoed back so a
  stored result records which bytes it came from. (string, required)
- `source.size_bytes`: How many bytes that source held. (integer, required)
- `execution.pipeline`: Which internal pipeline ran, identified for support rather than for
  branching. (string, required)
- `artifacts[].artifact_id`: Stable identifier for this artifact, derived from the source, the tool
  contract version, and the operation's inputs — so the same call over the same bytes names the same
  artifact, and a tool contract bump deliberately names a different one. (string, required)
- `artifacts[].uri`: Where the bytes are, as `workspace://artifacts/<name>`, relative to the
  workspace directory you mounted. No host filesystem path is ever disclosed. (string, required)
- `artifacts[].media_type`: The IANA media type of the bytes, such as audio/wav, image/jpeg or
  video/mp4. (string, required)
- `artifacts[].size_bytes`: How many bytes the file holds, for a caller budgeting a read. (integer,
  required)
- `artifacts[].sha256`: Checksum of the produced bytes, as sha256: followed by 64 lowercase
  hexadecimal characters. Note the prefix: a source's expected_sha256 carries none, because that one
  is a value you send and this one is a value you verify. (string, required)
- `artifacts[].source_range`: Which part of the original source these bytes cover, in the source's
  own timeline. This is what correlates one artifact with another taken from the same source, and it
  is how audio and frames are lined up when neither carries the other's stream. (object, required)
- `artifacts[].source_range.time_domain`: Always "source": these times are the source's own, not an
  output file's. ("source", optional, default `"source"`)
- `artifacts[].source_range.start_ns`: Where the span starts, in nanoseconds from the start of the
  source. One second is 1000000000. Included in the span. (integer, required)
- `artifacts[].source_range.end_ns`: Where the span ends, in nanoseconds, and must be greater than
  start_ns. Excluded from the span, so [0, 1000000000) is the first second. (integer, required)
- `artifacts[].source_range.discontinuity`: On a returned range, whether a timeline break was
  measured inside it. Several tools refuse a requested range that sets it. (boolean, optional,
  default `false`)
- `artifacts[].access_class`: Always "workspace": the bytes are reachable only through the workspace
  directory, and there is no download endpoint and no signed URL. ("workspace", optional, default
  `"workspace"`)
- `artifacts[].immutable`: Always true. A published artifact is never rewritten, so its checksum
  stays valid and a repeated call under the same idempotency key returns this same reference. (true,
  optional, default `true`)
- `pipeline.image`: The container image the pipeline ran in. (string, required)
- `pipeline.gstreamer`: The GStreamer version inside that image. (string, required)
- `pipeline.elements`: The pipeline elements, in order. Diagnostic — no caller may supply these.
  (string[], required)
- `metrics.bus_outcome`: How the pipeline finished: eos for a clean end of stream, error, or
  cancelled. Null when no pipeline was built, which is what a source or authorization failure looks
  like. ("eos" | "error" | "cancelled" | null, optional, default `null`)
- `metrics.pipeline_final_state`: Always "NULL" when a pipeline ran, which is the evidence it was
  torn down rather than left alive. Null when none was built. ("NULL" | null, optional, default
  `null`)

Not every tool carries all of them: `list_workspace_inputs` reports no `source`.

### `list_workspace_inputs`

List the media sources available in this workspace. Call this first: each entry carries the exact
uri and expected_sha256 to pass as another tool's source argument. Copy those two values through
unchanged — never invent or recompute a checksum. It lists regular files directly in the input
folder, in name order; dotfiles, sub-folders and symbolic links are left out, and no filesystem path
appears in the reply.

#### Pass

- Nothing beyond the shared arguments.

#### Get back

- `data`: What is addressable in the served workspace, in a stable order.  `truncated` is honest
  rather than decorative: the listing is bounded, so a directory holding more than the bound returns
  a prefix and says so instead of hashing an unbounded set. No host path appears here — the URIs are
  the addressing scheme, and a filesystem path in a reply would be a second, unverifiable way to
  name the same file. (object | null, required)
- `data.workspace_id`: The workspace this server serves. You do not need it to call anything — every
  media tool addresses this workspace when the argument is absent — so pass it back only to have a
  later call refused if the server has been restarted onto a different one. (string, required)
- `data.sources`: Every source you may address, in name order. Empty when the input folder holds no
  usable file, which is an answer rather than a failure. (object[], required)
- `data.sources[].uri`: Pass this as source.uri, unchanged. It is a `workspace://inputs/<name>`
  address and never a filesystem path. (string, required)
- `data.sources[].expected_sha256`: Pass this as source.expected_sha256, unchanged: 64 lowercase
  hexadecimal characters with no sha256: prefix. Never compute your own — an invented digest is
  refused. (string, required)
- `data.sources[].size_bytes`: How large the source is, so a caller can check it against a tool's
  limits before spending a call on a source over the operating envelope. (integer, required)
- `data.truncated`: True when the folder held more sources than this listing returns. The bound is
  32, and there is no pagination cursor: reduce what is in the folder rather than asking again.
  (boolean, required)
- `metrics`: What the run cost. For your logs rather than your logic. (object, required)

### `probe_video`

Inspect an authorized finite video source: container, duration, seekability, and per-stream codec,
size, frame rate and pixel aspect ratio. Stream numbers start at zero per kind, so one video track
plus one audio track means two streams both numbered 0. Anything the source does not report comes
back null, never zero and never guessed. It accepts longer sources than the tools that write output
do, so it is the cheap way to check a duration first.

#### Pass

- `source`: Which file a tool should work on, and the exact bytes it must contain. (object,
  required)
- `source.uri`: The source file, addressed as `workspace://inputs/<name>`. A file already placed
  under the workspace input root; a filesystem path, an http URL, and a workspace://artifacts/...
  reference are all refused with SOURCE_UNAVAILABLE. (string, required)
- `source.expected_sha256`: The file's SHA-256 as 64 lowercase hexadecimal characters, with no
  sha256: prefix. It is verified before any media is read, and a mismatch is reported as
  SOURCE_CHECKSUM_MISMATCH, so the call commits to those exact bytes. (string, required)
- `execution`: How long a metadata read may take. Lower than the media tools, because nothing
  decodes. (object, optional)
- `execution.timeout_seconds`: Give up after this many seconds and return DEADLINE_EXCEEDED. Capped
  at 30 for a metadata read, which decodes nothing. (integer, optional, default `30`)

#### Get back

- `data`: What a video source contains, read from the container without decoding a frame. (object |
  null, required)
- `data.container`: The container's media type, such as video/quicktime. Null when unrecognized.
  (string | null, required)
- `data.duration_ns`: How long the source runs, in nanoseconds. Null when the container does not
  declare a duration — never zero, and never estimated. (integer | null, required)
- `data.seekable`: Whether the source supports seeking. False means the tools that address a
  timestamp cannot serve this source. (boolean, required)
- `data.has_audio`: Whether the source carries at least one audio track. (boolean, required)
- `data.video_streams`: Every video track, in container order. (object[], required)
- `data.video_streams[].index`: Position among the video tracks, from 0. Numbering is per kind, so a
  file with one video and one audio track reports two streams both numbered 0. (integer, required)
- `data.video_streams[].codec`: The video codec, such as H.264. (string, required)
- `data.video_streams[].width`: Coded width in pixels, or null when the container does not declare
  it. (integer | null, required)
- `data.video_streams[].height`: Coded height in pixels, or null when the container does not declare
  it. (integer | null, required)
- `data.video_streams[].frame_rate_numerator`: Numerator of the frame rate as an exact fraction —
  30000/1001 rather than 29.97, because a float cannot hold a broadcast rate. Null on a
  variable-frame-rate source. (integer | null, required)
- `data.video_streams[].frame_rate_denominator`: Denominator of that fraction. Null on a
  variable-frame-rate source. (integer | null, required)
- `data.video_streams[].pixel_aspect_ratio_numerator`: Numerator of the pixel aspect ratio. Anything
  other than 1/1 means the coded pixels are not square, and the tools that write images correct for
  it so what you receive is. (integer | null, required)
- `data.video_streams[].pixel_aspect_ratio_denominator`: Denominator of the pixel aspect ratio.
  (integer | null, required)
- `data.video_streams[].variable_frame_rate`: True when the source has no single frame rate, in
  which case the two frame-rate fields are null rather than an averaged guess. (boolean, required)
- `data.audio_streams`: Every audio track, in container order. (object[], required)
- `data.audio_streams[].index`: Position among the audio tracks, from 0. Numbering is per kind, as
  above. (integer, required)
- `data.audio_streams[].codec`: The audio codec, such as AAC. (string, required)
- `data.audio_streams[].channels`: How many channels, or null when the container does not declare
  it. (integer | null, required)
- `data.audio_streams[].sample_rate_hz`: Samples per second, or null when the container does not
  declare it. (integer | null, required)
- `execution`: What produced this answer: tool contract version, pipeline, configuration, and
  whether the answer is reproducible. Built before the first possible failure, so even the earliest
  error result carries it. (object, required)
- `execution.tool_contract`: The tool and its contract version, as `name@x.y.z`. Caller-visible
  rather than bookkeeping: it scopes idempotency replay and is hashed into artifact identifiers, so
  a bump stops an older call replaying and renames what it produces. (string, required)
- `execution.configuration`: Which server configuration was in force, identified the same way.
  (string, required)
- `execution.reproducibility`: "deterministic" means the same input yields the same output forever.
  "model_bound" means a model was involved, so the same call can answer differently if the model
  changes — never cache a model_bound answer as though it were a fact about the source.
  ("deterministic" | "model_bound", required)
- `execution.model_profile`: Which pinned model profile answered, present only when reproducibility
  is model_bound. Null for every deterministic tool. (string | null, optional, default `null`)
- `metrics`: What the run cost. For your logs rather than your logic. (object, required)

### `probe_audio`

Inspect an authorized standalone audio source: container, duration, seekability, and per-stream
codec, channels, sample rate, and bitrate. Metadata only — no other tool here accepts a standalone
audio source, and extract_audio needs an MP4 that also carries H.264 video.

#### Pass

- `source`: Which file a tool should work on, and the exact bytes it must contain. (object,
  required)
- `source.uri`: The source file, addressed as `workspace://inputs/<name>`. A file already placed
  under the workspace input root; a filesystem path, an http URL, and a workspace://artifacts/...
  reference are all refused with SOURCE_UNAVAILABLE. (string, required)
- `source.expected_sha256`: The file's SHA-256 as 64 lowercase hexadecimal characters, with no
  sha256: prefix. It is verified before any media is read, and a mismatch is reported as
  SOURCE_CHECKSUM_MISMATCH, so the call commits to those exact bytes. (string, required)
- `execution`: How long a metadata read may take. Lower than the media tools, because nothing
  decodes. (object, optional)
- `execution.timeout_seconds`: Give up after this many seconds and return DEADLINE_EXCEEDED. Capped
  at 30 for a metadata read, which decodes nothing. (integer, optional, default `30`)

#### Get back

- `data`: What a standalone audio source reports.  There is no `has_audio` counterpart to
  `ProbeVideoData`'s: a source with no audio stream is refused with `NO_AUDIO_STREAM`, so data
  always carries at least one stream. `has_video` is the honest way to say the source is not
  standalone audio without refusing it. (object | null, required)
- `data.container`: The container's media type, such as audio/mpeg. Null when unrecognized. (string
  | null, required)
- `data.duration_ns`: How long the source runs, in nanoseconds, or null when the container does not
  declare a duration. (integer | null, required)
- `data.seekable`: Whether the source supports seeking. (boolean, required)
- `data.has_video`: True when the source is not standalone audio after all. Reported rather than
  refused, so a caller who pointed this tool at a video learns why the answer looks thin. (boolean,
  required)
- `data.audio_streams`: Every audio track, in container order. Never empty — a source with none is
  refused with NO_AUDIO_STREAM. (object[], required)
- `data.audio_streams[].index`: Position among the audio tracks, from 0. Numbering is per kind, as
  above. (integer, required)
- `data.audio_streams[].codec`: The audio codec, such as AAC. (string, required)
- `data.audio_streams[].channels`: How many channels, or null when the container does not declare
  it. (integer | null, required)
- `data.audio_streams[].sample_rate_hz`: Samples per second, or null when the container does not
  declare it. (integer | null, required)
- `data.audio_streams[].bitrate_bps`: Stored bits per second, or null when the container does not
  declare it. (integer | null, required)
- `execution`: What produced this answer: tool contract version, pipeline, configuration, and
  whether the answer is reproducible. Built before the first possible failure, so even the earliest
  error result carries it. (object, required)
- `execution.tool_contract`: The tool and its contract version, as `name@x.y.z`. Caller-visible
  rather than bookkeeping: it scopes idempotency replay and is hashed into artifact identifiers, so
  a bump stops an older call replaying and renames what it produces. (string, required)
- `execution.configuration`: Which server configuration was in force, identified the same way.
  (string, required)
- `execution.reproducibility`: "deterministic" means the same input yields the same output forever.
  "model_bound" means a model was involved, so the same call can answer differently if the model
  changes — never cache a model_bound answer as though it were a fact about the source.
  ("deterministic" | "model_bound", required)
- `execution.model_profile`: Which pinned model profile answered, present only when reproducibility
  is model_bound. Null for every deterministic tool. (string | null, optional, default `null`)
- `metrics`: What the run cost. For your logs rather than your logic. (object, required)

### `extract_audio`

Produce aligned mono 16 kHz 16-bit PCM audio from finite video. Omit options.piece_duration_ns and
you get the whole extracted range as one WAV; name a length, with an overlap, to split it into
uniform pieces, each short enough for one transcription call and each placed on the original video's
timeline. At most 256 pieces fit in one reply, and a length needing more is refused with the
smallest one that fits. The artifacts list is the pieces in source order, so three numbers describe
the whole set and no per-piece record is published. The source must be an MP4 whose video is H.264
and whose chosen audio track is AAC at 8 to 48 kHz. An audio-only source is refused: this tool needs
a video track present even though it ignores it, so call probe_audio for a standalone audio file.

#### Pass

- `idempotency_key`: Your own name for one attempt, so that a retry returns the first attempt's
  recorded result instead of doing the work again. Reuse it with the same arguments to retry; reuse
  it with different arguments and the call is refused with IDEMPOTENCY_CONFLICT. Any string of 1 to
  256 characters is valid, and a UUID is a reasonable choice. (string, required)
- `source`: Which file a tool should work on, and the exact bytes it must contain. (object,
  required)
- `source.uri`: The source file, addressed as `workspace://inputs/<name>`. A file already placed
  under the workspace input root; a filesystem path, an http URL, and a workspace://artifacts/...
  reference are all refused with SOURCE_UNAVAILABLE. (string, required)
- `source.expected_sha256`: The file's SHA-256 as 64 lowercase hexadecimal characters, with no
  sha256: prefix. It is verified before any media is read, and a mismatch is reported as
  SOURCE_CHECKSUM_MISMATCH, so the call commits to those exact bytes. (string, required)
- `options`: Which part of the audio to take, from which track, and how it is cut into pieces.
  (object, optional)
- `options.source_range`: Which part of the source to extract. Omit for the whole source. (object |
  null, optional, default `null`)
- `options.stream_index`: Which audio track to take, counting from 0 among the audio tracks only.
  Read the available indexes from probe_video. (integer, optional, default `0`)
- `options.piece_duration_ns`: How long every published piece is, in nanoseconds; one second is
  1000000000. **Omit it for one piece covering the whole extracted range**, which is what a caller
  who is not fighting a transcription deadline wants. Set it to split: every piece is then exactly
  this long except the last, which stops at the end of the range and reports its own span.
  6000000000 is the value to reach for, with 3000000000 as the overlap that goes with it, because
  **a piece's span is the finest placement a transcript can get**: the route returns no word-level
  times, so six-second pieces locate speech to six seconds. Going longer trades that resolution away
  for fewer transcription calls, and 120000000000 is as far as it is worth going, being
  transcribe_audio's own deadline cap and so the longest piece that fits one call whatever the
  endpoint's throughput turns out to be. At most 256 pieces fit in one response, so a length that
  would need more over the range you asked for is refused with the smallest length that fits.
  Rounded down to a whole sample, which changes nothing for any whole number of milliseconds, and
  the applied figure comes back in the result. (integer | null, optional, default `null`)
- `options.overlap_ns`: How much of the previous piece each piece repeats, in nanoseconds, and the
  same for every adjacent pair. **Required whenever piece_duration_ns is set, and meaningless
  without it.** At most half of piece_duration_ns, so the pieces keep advancing. **Size it against
  the longest word that can land on a cut**, not against anything larger: a couple of seconds is
  generous, and 3000000000 is what goes with the recommended 6-second piece. What it buys: a word
  split by a cut is spoken whole inside at least one of the two pieces, so the shared span is
  transcribed twice and you keep whichever reading you prefer. 0 asks for none of that: pieces
  butt-join, and a word on a cut arrives as two fragments. Rounded down to a whole sample, like
  piece_duration_ns, and overlap_ns in the result is the figure that was applied — so anything under
  62500 ns is less than one sample at 16 kHz and comes back as 0, which is the butt-joined set
  rather than a nearly-touching one. (integer | null, optional, default `null`)
- `execution`: The deadline and the quality setting for one extraction. (object, optional)
- `execution.timeout_seconds`: Give up after this many seconds and return DEADLINE_EXCEEDED.
  (integer, optional, default `300`)
- `execution.quality_profile`: Always "balanced". The field exists so a second profile can be added
  without changing this request shape; there is no other value to pass today. ("balanced", optional,
  default `"balanced"`)

#### Get back

- `data`: What the extracted audio is, and the geometry of the pieces it came back as.  **There is
  no per-piece record here, deliberately.** `artifacts` on the result is the ordered piece list:
  each entry already carries the URI, the checksum and the span of the source it covers, so a second
  copy of any of that would be two things to keep true. Everything else a per-piece record could say
  is one of the three numbers below, because every piece is the same length and repeats the same
  amount of the piece before it.  Piece `i` covers `actual_source_range.start_ns + i *
  (piece_duration_ns - overlap_ns)` for `piece_duration_ns`. The last piece is the only exception:
  it stops at the end of the range. (object | null, required)
- `data.sample_rate_hz`: Always 16000. The rate speech models expect, so no caller has to resample.
  (16000, optional, default `16000`)
- `data.channels`: Always 1. Multi-channel input is downmixed to mono. (1, optional, default `1`)
- `data.sample_format`: Always S16LE: signed 16-bit samples, little-endian, uncompressed. ("S16LE",
  optional, default `"S16LE"`)
- `data.piece_count`: How many pieces were published, and therefore how many transcription calls
  this is. Always the length of artifacts. (integer, required)
- `data.requested_piece_duration_ns`: The piece length you asked for, echoed back, in nanoseconds.
  Null when you asked for one piece covering the whole range, because no length was named. (integer
  | null, required)
- `data.piece_duration_ns`: The piece length used, after rounding down to a whole sample. Every
  piece covers exactly this except the last, whose own artifact range says how much it covers. Never
  longer than the length you requested. (integer, required)
- `data.overlap_ns`: How much of the previous piece each piece re-covers, in nanoseconds. **The same
  for every adjacent pair**, which is what lets one number here replace a field on every piece. 0
  means the pieces butt-join. (integer, required)
- `data.requested_source_range`: The range you asked for, echoed back. Null when you asked for the
  whole source. (object | null, required)
- `data.actual_source_range`: The range the pieces cover between them, which is what to trust.
  Compare it with the requested range rather than assuming they match, in **either** direction. The
  start can be later than the instant that was asked for, because an audio stream can start late.
  The end can be up to one 16 kHz sample — 62500 ns — *past* the range asked for, because a range
  end that is not itself a whole number of samples leaves a final sample that opens inside the range
  and closes after it: that sample's own timestamp is inside what you asked for, so it is written
  rather than dropped, and this field says where the audio really ends. Every interior piece
  boundary is exact, so this affects only the last one. (object, required)
- `artifacts`: **The pieces, in source order — this list is the set.** Every file this call
  published is one WAV piece, so the nth entry is the nth piece and nothing has to be looked up by
  id. Each entry's source_range is the span of the original video it covers, and it is the record
  transcribe_audio reads to place a transcript. Read the bytes from your workspace directory. Empty
  on any outcome that published nothing, including a cancelled run: publication is atomic, so a
  failure leaves no half-written file behind. (object[], optional)
- `execution`: What produced this answer: tool contract version, pipeline, configuration, and
  whether the answer is reproducible. Built before the first possible failure, so even the earliest
  error result carries it. (object, required)
- `execution.tool_contract`: The tool and its contract version, as `name@x.y.z`. Caller-visible
  rather than bookkeeping: it scopes idempotency replay and is hashed into artifact identifiers, so
  a bump stops an older call replaying and renames what it produces. (string, required)
- `execution.configuration`: Which server configuration was in force, identified the same way.
  (string, required)
- `execution.reproducibility`: "deterministic" means the same input yields the same output forever.
  "model_bound" means a model was involved, so the same call can answer differently if the model
  changes — never cache a model_bound answer as though it were a fact about the source.
  ("deterministic" | "model_bound", required)
- `execution.model_profile`: Which pinned model profile answered, present only when reproducibility
  is model_bound. Null for every deterministic tool. (string | null, optional, default `null`)
- `pipeline`: Which media runtime produced the bytes, for reproducing a result later. (object |
  null, required)
- `metrics`: What the run cost and how the pipeline ended. For your logs rather than your logic.
  (object, required)

### `sample_frames`

Produce bounded timestamped JPEG samples from finite video, each carrying the time asked for beside
the time actually reached. Cost follows the source range rather than the number of images, so one
sample taken from a five-minute range still decodes five minutes — keep the range tight. Two
selection modes: interval places targets across the range, and keyframe returns one image per codec
access point instead, naming no instants and reporting whether the frame ceiling cut the list short.
An interval_ns shorter than the gap between real frames lands several requests on the same frame and
returns one artifact each with identical bytes. Images are at most 1280x720, never stretched and
never enlarged, and only stream 0 is supported.

#### Pass

- `idempotency_key`: Your own name for one attempt, so that a retry returns the first attempt's
  recorded result instead of doing the work again. Reuse it with the same arguments to retry; reuse
  it with different arguments and the call is refused with IDEMPOTENCY_CONFLICT. Any string of 1 to
  256 characters is valid, and a UUID is a reasonable choice. (string, required)
- `source`: Which file a tool should work on, and the exact bytes it must contain. (object,
  required)
- `source.uri`: The source file, addressed as `workspace://inputs/<name>`. A file already placed
  under the workspace input root; a filesystem path, an http URL, and a workspace://artifacts/...
  reference are all refused with SOURCE_UNAVAILABLE. (string, required)
- `source.expected_sha256`: The file's SHA-256 as 64 lowercase hexadecimal characters, with no
  sha256: prefix. It is verified before any media is read, and a mismatch is reported as
  SOURCE_CHECKSUM_MISMATCH, so the call commits to those exact bytes. (string, required)
- `options`: Which moments to sample, and where to stop. (object, required)
- `options.source_range`: Where in the source to sample. Required, and the one lever over cost:
  decoding runs across this whole range whether it yields one image or a hundred. (object, required)
- `options.mode`: Which frames to select. "interval" places targets at the range start plus whole
  multiples of interval_ns and takes the first decoded frame at or after each. "keyframe" takes
  every codec access point in the range instead — the frames that are independently decodable and
  therefore valid seek targets — so it names no instants and needs no interval. How many there are
  is a property of the source, not of the request, so the reply may be a prefix and says so.
  ("interval" | "keyframe", optional, default `"interval"`)
- `options.interval_ns`: How far apart the sampled moments are, in nanoseconds — 1000000000 for one
  per second. **Required when mode is "interval", and refused in "keyframe" mode** rather than
  accepted and ignored. A value shorter than the gap between real frames lands several requests on
  the same frame and returns duplicate bytes rather than deduplicating them. (integer | null,
  optional, default `null`)
- `options.max_frames`: Stop after this many images, at most 128. A ceiling on the reply rather than
  on the work: reaching it does not shorten the range that gets decoded. (integer, required)
- `options.stream_index`: Which video track. Only 0 is supported today. (integer, optional, default
  `0`)
- `execution`: The deadline and the quality setting for one sampling run. (object, optional)
- `execution.timeout_seconds`: Give up after this many seconds and return DEADLINE_EXCEEDED. Worth
  setting deliberately here, because cost follows the source range rather than the image count.
  (integer, optional, default `300`)
- `execution.quality_profile`: Always "balanced". The field exists so a second profile can be added
  without changing this request shape; there is no other value to pass today. ("balanced", optional,
  default `"balanced"`)

#### Get back

- `data`: The sampled frames, and the sampling that produced them. (object | null, required)
- `data.requested_source_range`: The range you asked to sample, echoed back. (object, required)
- `data.actual_source_range`: The range the returned frames actually span, from the first frame
  reached to the last. Narrower than requested whenever max_frames stopped the run early. (object,
  required)
- `data.mode`: Which selection rule was used, echoed back. ("interval" | "keyframe", required)
- `data.interval_ns`: The interval used, echoed back, in nanoseconds. Null in "keyframe" mode, which
  uses none. (integer | null, required)
- `data.max_frames`: The ceiling used, echoed back. (integer, required)
- `data.stream_index`: The video track sampled. (integer, required)
- `data.truncated`: True when the range held more selectable frames than max_frames returned, so
  this list is a prefix rather than the whole answer. In "interval" mode a caller can work that out
  from the range and the interval; in "keyframe" mode the count depends on the source and is
  knowable only after the run. There is no cursor — narrow the range. (boolean, required)
- `data.frames`: One entry per sampled moment, in source order. Never empty on success: a range that
  yielded no frame is a FRAME_NOT_FOUND failure rather than an empty list. (object[], required)
- `data.frames[].frame_id`: Identifier for this frame, stable across a replayed call. **Safe to key
  on across calls**: it is derived from everything that decided these bytes — the source's checksum,
  this tool's contract and configuration, the video stream index you selected, and both the
  requested and the achieved timestamp — so two different sources never share one. Identical to this
  frame's artifact id. **It is not a content hash**: two requested instants that land on one decoded
  frame produce byte-identical JPEGs under different ids. Compare the artifact's sha256 to tell
  whether two frames hold the same bytes. (string, required)
- `data.frames[].target_pts_ns`: The instant asked for, in nanoseconds — the range start plus a
  whole number of intervals. Kept beside the achieved timestamp rather than replaced by it. **Null
  in "keyframe" mode**, where selection is by position in the stream and no instant was ever
  requested; reporting the achieved timestamp here instead would claim a request the caller never
  made. (integer | null, required)
- `data.frames[].is_access_point`: Whether this frame is an independently decodable codec access
  point, and therefore a valid seek target. Always true in "keyframe" mode, which selects on exactly
  this. **Null in "interval" mode**, where selection never consulted the flag. (boolean | null,
  required)
- `data.frames[].source_pts_ns`: The instant actually reached, in nanoseconds, which is the frame's
  own presentation timestamp in the source. **Store this, not the target**: video has frames only
  where it has frames, so the two differ by up to one frame duration. (integer, required)
- `data.frames[].source_duration_ns`: How long this frame is shown in the source, in nanoseconds.
  Together with the timestamp it gives the half-open instant the image is valid for. (integer,
  required)
- `data.frames[].width`: Width of the written image in pixels, at most 1280. Already corrected for a
  non-square pixel aspect ratio, so it is a display size rather than a coded one. (integer,
  required)
- `data.frames[].height`: Height of the written image in pixels, at most 720. (integer, required)
- `data.frames[].artifact`: Where the JPEG is. The same reference also appears in the result's
  artifacts. (object, required)
- `data.frames[].evidence`: What to cite when an observation about this frame is stored or reported.
  (object, required)
- `artifacts`: Every file this call published, as references rather than bytes. Read them from your
  workspace directory. Empty on any outcome that published nothing, including a cancelled run:
  publication is atomic, so a failure leaves no half-written file behind. (object[], optional)
- `execution`: What produced this answer: tool contract version, pipeline, configuration, and
  whether the answer is reproducible. Built before the first possible failure, so even the earliest
  error result carries it. (object, required)
- `execution.tool_contract`: The tool and its contract version, as `name@x.y.z`. Caller-visible
  rather than bookkeeping: it scopes idempotency replay and is hashed into artifact identifiers, so
  a bump stops an older call replaying and renames what it produces. (string, required)
- `execution.configuration`: Which server configuration was in force, identified the same way.
  (string, required)
- `execution.reproducibility`: "deterministic" means the same input yields the same output forever.
  "model_bound" means a model was involved, so the same call can answer differently if the model
  changes — never cache a model_bound answer as though it were a fact about the source.
  ("deterministic" | "model_bound", required)
- `execution.model_profile`: Which pinned model profile answered, present only when reproducibility
  is model_bound. Null for every deterministic tool. (string | null, optional, default `null`)
- `pipeline`: Which media runtime produced the images, for reproducing a result later. (object |
  null, required)
- `metrics`: What the run cost and how the pipeline ended. For your logs rather than your logic.
  (object, required)
- `metrics.decoded_frame_count`: How many frames were decoded to answer. **Compare it with
  selected_frame_count to see the cost of a wide range**: one image out of a five-minute range
  decodes thousands. (integer, optional, default `0`)
- `metrics.selected_frame_count`: How many of those frames were returned. (integer, optional,
  default `0`)

### `clip_video`

Cut one source range of finite video into an independently playable video-only MP4. There is no
audio track: call extract_audio with the same source range for that. Keyframe-aligned by default,
which moves the start earlier and returns more footage than asked for; frame-exact on request, which
re-encodes. The end can run past the range you asked for too, so never assume the clip sits inside
it — compare the returned range with yours, and read start_drift_ns for how far the start moved.

#### Pass

- `idempotency_key`: Your own name for one attempt, so that a retry returns the first attempt's
  recorded result instead of doing the work again. Reuse it with the same arguments to retry; reuse
  it with different arguments and the call is refused with IDEMPOTENCY_CONFLICT. Any string of 1 to
  256 characters is valid, and a UUID is a reasonable choice. (string, required)
- `source`: Which file a tool should work on, and the exact bytes it must contain. (object,
  required)
- `source.uri`: The source file, addressed as `workspace://inputs/<name>`. A file already placed
  under the workspace input root; a filesystem path, an http URL, and a workspace://artifacts/...
  reference are all refused with SOURCE_UNAVAILABLE. (string, required)
- `source.expected_sha256`: The file's SHA-256 as 64 lowercase hexadecimal characters, with no
  sha256: prefix. It is verified before any media is read, and a mismatch is reported as
  SOURCE_CHECKSUM_MISMATCH, so the call commits to those exact bytes. (string, required)
- `options`: One source range cut out of a video, and the caller's one cost-versus-fidelity choice.
  `start_alignment="keyframe"` (the default) copies compressed video with no encoder: near-instant
  and lossless, but the start moves **back** to the codec access point at or before the request, so
  the clip contains footage before what was asked for. That is reported as a negative
  `start_drift_ns` and in `actual_source_range`, and it is never capped. `exact` decodes and
  re-encodes from the requested nanosecond at the source's own reported bitrate: the start is
  frame-exact, it is slower, and the bytes are new — it claims exactness, never visual equivalence.
  `exact` is refused on a source that reports no video bitrate; `keyframe` still works on one.
  Either way the artifact is **video-only**. Call `extract_audio` with the same source range for the
  audio. (object, required)
- `options.source_range`: A half-open span of the source's own timeline, measured in integer
  nanoseconds. (object, required)
- `options.start_alignment`: keyframe: lossless copy, and the start moves earlier to a keyframe, so
  more footage is returned than requested. exact: re-encoded, and the start is the requested
  nanosecond. ("keyframe" | "exact", optional, default `"keyframe"`)
- `execution`: The deadline and the quality setting for one cut. (object, optional)
- `execution.timeout_seconds`: Give up after this many seconds and return DEADLINE_EXCEEDED.
  (integer, optional, default `300`)
- `execution.quality_profile`: Always "balanced". The field exists so a second profile can be added
  without changing this request shape; there is no other value to pass today. ("balanced", optional,
  default `"balanced"`)

#### Get back

- `data`: What the clip is, and where it really came from.  `start_drift_ns` is signed and is the
  whole honesty of this contract: negative where keyframe alignment moved the start back to an
  access point before the request, zero where the start landed on the requested nanosecond, positive
  where the first frame at or after the request lies after it. It is derived from the two ranges and
  validated against them, so a service that echoed the request instead of measuring the pipeline
  cannot report a drift of zero.  **`actual_source_range` describes the bytes that were written, not
  a subset of the request.** It is the presentation extent of the copied access units, so its end
  may fall after the requested end — by the final frame's own duration in either alignment, and by
  up to one group of pictures in `keyframe` alignment on a reordered source. A holder of this model
  must therefore compare the two ranges rather than assuming containment;
  `docs/using/contract-semantics.md#time-semantics` owns that rule, and its `discontinuity` flag is
  measured rather than assumed.  The clip carries no audio track by construction: `clip_video` cuts
  one video stream. (object | null, required)
- `data.container`: Always video/mp4. ("video/mp4", optional, default `"video/mp4"`)
- `data.video_codec`: Always H.264, whether the clip was copied or re-encoded. ("video/x-h264",
  optional, default `"video/x-h264"`)
- `data.audio_included`: Always false. One artifact carries one stream; call extract_audio with this
  same range for the audio. (false, optional, default `false`)
- `data.start_alignment`: Which alignment was used, echoed back. ("keyframe" | "exact", required)
- `data.re_encoded`: Whether the bytes were re-encoded. False for a keyframe-aligned copy, where the
  bytes are the source's own; true for a frame-exact cut. (boolean, required)
- `data.frame_count`: How many video frames the clip holds. (integer, required)
- `data.requested_source_range`: The range you asked for, echoed back. (object, required)
- `data.actual_source_range`: The range the written bytes really cover, measured from the pipeline.
  **It is not guaranteed to sit inside the requested range** — the end can fall past the requested
  end by the final frame's duration, or by up to one group of pictures under keyframe alignment.
  Compare the two rather than assuming containment. (object, required)
- `data.start_drift_ns`: Signed nanoseconds from the requested start to the achieved one: negative
  where keyframe alignment moved the start earlier, zero where it landed exactly, positive where the
  first usable frame lies later. Derived from the two ranges and validated against them, so a
  service that echoed the request cannot report zero. (integer, required)
- `artifacts`: Every file this call published, as references rather than bytes. Read them from your
  workspace directory. Empty on any outcome that published nothing, including a cancelled run:
  publication is atomic, so a failure leaves no half-written file behind. (object[], optional)
- `execution`: What produced this answer: tool contract version, pipeline, configuration, and
  whether the answer is reproducible. Built before the first possible failure, so even the earliest
  error result carries it. (object, required)
- `execution.tool_contract`: The tool and its contract version, as `name@x.y.z`. Caller-visible
  rather than bookkeeping: it scopes idempotency replay and is hashed into artifact identifiers, so
  a bump stops an older call replaying and renames what it produces. (string, required)
- `execution.configuration`: Which server configuration was in force, identified the same way.
  (string, required)
- `execution.reproducibility`: "deterministic" means the same input yields the same output forever.
  "model_bound" means a model was involved, so the same call can answer differently if the model
  changes — never cache a model_bound answer as though it were a fact about the source.
  ("deterministic" | "model_bound", required)
- `execution.model_profile`: Which pinned model profile answered, present only when reproducibility
  is model_bound. Null for every deterministic tool. (string | null, optional, default `null`)
- `pipeline`: Which media runtime produced the clip, for reproducing a result later. (object | null,
  required)
- `pipeline.encoder`: The encoder that produced re-encoded bytes, and the setting chosen per source.
  Absent for a remuxed clip, because nothing encoded anything. Present values are hashed into
  artifact identity, so a keyframe-aligned clip and a frame-exact clip of the same range are
  different artifacts rather than one artifact with two histories. (object | null, optional, default
  `null`)
- `metrics`: What the run cost and how the pipeline ended. For your logs rather than your logic.
  (object, required)

### `chunk_video`

Split a whole finite video into bounded, independently playable video-only MP4 chunks. There is no
audio track: call extract_audio with a chunk's reported source range for that. Cuts land on the
source's own keyframes, so the requested duration is a maximum and each chunk reports the boundary
it achieved, usually shorter than requested. Up to 128 chunks come back in order, checked to tile
the whole source with no gap and no overlap, and publication is all or nothing: a failure leaves no
chunks and a retry redoes the whole video. There is no way to chunk only part of a source — that is
clip_video.

#### Pass

- `idempotency_key`: Your own name for one attempt, so that a retry returns the first attempt's
  recorded result instead of doing the work again. Reuse it with the same arguments to retry; reuse
  it with different arguments and the call is refused with IDEMPOTENCY_CONFLICT. Any string of 1 to
  256 characters is valid, and a UUID is a reasonable choice. (string, required)
- `source`: Which file a tool should work on, and the exact bytes it must contain. (object,
  required)
- `source.uri`: The source file, addressed as `workspace://inputs/<name>`. A file already placed
  under the workspace input root; a filesystem path, an http URL, and a workspace://artifacts/...
  reference are all refused with SOURCE_UNAVAILABLE. (string, required)
- `source.expected_sha256`: The file's SHA-256 as 64 lowercase hexadecimal characters, with no
  sha256: prefix. It is verified before any media is read, and a mismatch is reported as
  SOURCE_CHECKSUM_MISMATCH, so the call commits to those exact bytes. (string, required)
- `options`: What the caller asks for, which is a duration and never a set of boundaries.
  **`target_chunk_duration_ns` is a maximum, and the achieved boundary is a measurement.** Chunking
  is a remux, so every cut falls on one of the source's own codec access points: a chunk holds as
  many whole groups of pictures as fit within the requested duration and never fewer than one, so it
  is routinely *shorter* than the request and only longer where a single group exceeds it. The
  result reports the achieved boundary of every chunk rather than echoing the arithmetic back
  (`docs/using/contract-semantics.md#time-semantics`).  The whole source is chunked. There is no
  sub-range option: a caller wanting one range wants `clip_video`, and a range would have to be
  gated into a graph that ends in a muxer, which is the one thing a chunking pipeline must never do.
  (object, optional)
- `options.target_chunk_duration_ns`: Integer nanoseconds, and a maximum rather than a boundary:
  chunks land on the source's own keyframes and are usually shorter. The whole source is chunked and
  at most 128 chunks are returned, so this must be at least the source duration divided by that
  limit or the request is refused. (integer, optional, default `300000000000`)
- `execution`: The deadline and the quality setting for one chunking run. (object, optional)
- `execution.timeout_seconds`: Give up after this many seconds and return DEADLINE_EXCEEDED.
  (integer, optional, default `300`)
- `execution.quality_profile`: Always "balanced". The field exists so a second profile can be added
  without changing this request shape; there is no other value to pass today. ("balanced", optional,
  default `"balanced"`)

#### Get back

- `data`: The chunk set, and the two facts that make it usable: coverage and honesty.  **Coverage is
  validated, not promised.** The chunks are ordered, gapless, and non-overlapping — each one's end
  is the next one's start — and `actual_source_range` is exactly their span. A service that
  published a gap, an overlap, or a span it did not measure cannot serialize this model.
  `requested_source_range` is the whole source as the container reports it, and
  `actual_source_range` is the extent the copied access units really cover. The two differ
  routinely: a container whose audio track outlasts its video track reports a longer duration than a
  video-only chunk set can cover.  **A short final chunk is a chunk.** It is published, never padded
  and never dropped, because dropping it would leave the tail of the source uncovered while the
  envelope requires the chunks to cover it once
  (`docs/using/contract-semantics.md#media-operating-envelope`). `final_chunk_is_short` answers that
  question of the envelope's and is derived from the measured boundaries rather than declared — but
  it is not a claim about the others: the requested duration is a maximum, so **any** chunk may be
  shorter than it wherever the source's groups of pictures do not divide it evenly. Read each
  chunk's own range for its length.  Nothing is re-encoded: `re_encoded` is fixed false because the
  pipeline carries no encoder at all, which is what makes chunking near-instant and lossless. The
  chunks carry no audio track, for the same reason `clip_video` does not: one video stream is
  copied. (object | null, required)
- `data.container`: Always video/mp4, for every chunk. ("video/mp4", optional, default
  `"video/mp4"`)
- `data.video_codec`: Always H.264, copied from the source. ("video/x-h264", optional, default
  `"video/x-h264"`)
- `data.audio_included`: Always false. Call extract_audio with a chunk's reported source range for
  its audio. (false, optional, default `false`)
- `data.re_encoded`: Always false. The pipeline carries no encoder at all, which is what makes
  chunking near-instant and lossless. (false, optional, default `false`)
- `data.requested_chunk_duration_ns`: The target duration you asked for, echoed back, in
  nanoseconds. (integer, required)
- `data.requested_source_range`: The whole source, as the container reports its duration. Not
  something you asked for — this tool always chunks everything. (object, required)
- `data.actual_source_range`: The extent the chunks really cover, exactly their span. Routinely
  shorter than the requested range: a container whose audio outlasts its video reports a longer
  duration than a video-only chunk set can cover. (object, required)
- `data.chunk_count`: How many chunks were published. (integer, required)
- `data.final_chunk_is_short`: Whether the last chunk came out shorter than the requested duration.
  **Not a claim about the others**: the duration is a maximum, so any chunk may be shorter wherever
  the source's groups of pictures do not divide it evenly. Read each chunk's own range. (boolean,
  required)
- `data.chunks`: Every chunk, in source order, each with the range its bytes really cover. Validated
  to be gapless and non-overlapping: one chunk's end is the next one's start. (object[], required)
- `data.chunks[].chunk_id`: Identifier for this chunk, stable across a replayed call. **Safe to key
  on across calls**: it is derived from everything that decided these bytes — the source's checksum,
  this tool's contract and configuration, the chunk duration you asked for, and this chunk's index
  and measured boundaries — so two different sources never share one. Identical to this chunk's
  artifact id. **It is not a content hash**: the requested duration is a maximum quantized to the
  source's own access points, so two requests that differ only in that number can produce
  byte-identical chunks under different ids. Compare the artifact's sha256 to tell whether two
  chunks hold the same bytes. (string, required)
- `data.chunks[].index`: Position in the chunk set, from 0, in source order with no gaps. (integer,
  required)
- `data.chunks[].source_range`: Which part of the source these bytes cover, measured from the
  pipeline. **The chunk's own timeline restarts at zero inside the file**, so this range is the only
  thing that maps it back to the source — and the only place to read a chunk's real duration.
  (object, required)
- `data.chunks[].frame_count`: How many video frames this chunk holds. (integer, required)
- `data.chunks[].artifact`: Where this chunk's MP4 is. The same reference also appears in artifacts.
  (object, required)
- `artifacts`: Every file this call published, as references rather than bytes. Read them from your
  workspace directory. Empty on any outcome that published nothing, including a cancelled run:
  publication is atomic, so a failure leaves no half-written file behind. (object[], optional)
- `execution`: What produced this answer: tool contract version, pipeline, configuration, and
  whether the answer is reproducible. Built before the first possible failure, so even the earliest
  error result carries it. (object, required)
- `execution.tool_contract`: The tool and its contract version, as `name@x.y.z`. Caller-visible
  rather than bookkeeping: it scopes idempotency replay and is hashed into artifact identifiers, so
  a bump stops an older call replaying and renames what it produces. (string, required)
- `execution.configuration`: Which server configuration was in force, identified the same way.
  (string, required)
- `execution.reproducibility`: "deterministic" means the same input yields the same output forever.
  "model_bound" means a model was involved, so the same call can answer differently if the model
  changes — never cache a model_bound answer as though it were a fact about the source.
  ("deterministic" | "model_bound", required)
- `execution.model_profile`: Which pinned model profile answered, present only when reproducibility
  is model_bound. Null for every deterministic tool. (string | null, optional, default `null`)
- `pipeline`: Which media runtime produced the chunks, for reproducing a result later. (object |
  null, required)
- `metrics`: What the run cost and how the pipeline ended. For your logs rather than your logic.
  (object, required)
- `metrics.chunk_count`: How many chunks the pipeline published, as measured during the run. Null
  when no pipeline was built. Read data.chunk_count for the answer; this one is a diagnostic.
  (integer | null, optional, default `null`)

### `transcribe_audio`

Turn speech in a WAV artifact this server published into timestamped text, already mapped onto the
original video's timeline — you never add an offset. It takes the artifact extract_audio returned,
not a source, and it needs no range because the artifact is the range: to transcribe part of a
video, extract that part first. Segments come back ordered and non-overlapping in source
nanoseconds, each citing the audio artifact, and audio with no speech is a successful empty
transcript rather than a failure. The operator decides which models are offered; there is no prompt
and no speaker labels. A transcript too large for one response is refused rather than shortened.
Optionally publishes a WebVTT sidecar; the inline segments stay authoritative. Models offered as
options.model_profile: speech-to-text (default).

#### Pass

- `idempotency_key`: Your own name for one attempt, so that a retry returns the first attempt's
  recorded result instead of doing the work again. Reuse it with the same arguments to retry; reuse
  it with different arguments and the call is refused with IDEMPOTENCY_CONFLICT. Any string of 1 to
  256 characters is valid, and a UUID is a reasonable choice. (string, required)
- `audio`: The audio to transcribe, as a reference to an artifact this server published earlier.
  This is **not** a source argument. A `workspace://inputs/...` URI is refused: this tool
  transcribes what `extract_audio` produced rather than a container it would have to demux itself,
  and an artifact input travels through its own explicitly named channel, because an artifact is
  output only. (object, required)
- `audio.artifact_uri`: The WAV, as `workspace://artifacts/<name>`. Copy it unchanged from an
  extract_audio reply. A workspace://inputs/... URI is refused. (string, required)
- `audio.expected_sha256`: The artifact's checksum, as sha256: followed by 64 lowercase hexadecimal
  characters. **Note the prefix**: this is copied verbatim from an artifact's own sha256, unlike a
  source's expected_sha256, which carries none. (string, required)
- `options`: How to transcribe, and what to publish alongside the transcript. (object, optional)
- `options.language`: A language hint, as a BCP-47 tag such as en. Omit to let the model detect it.
  A hint is not a guarantee: the language the model actually reports comes back per segment, and it
  may differ from the hint on multilingual audio. (string | null, optional, default `null`)
- `options.publish_subtitles`: When true, a WebVTT sidecar is published as its own artifact
  alongside the inline segments, for a player that wants to display captions. **The inline segments
  remain authoritative**: the sidecar is derived from them, carries the same source times at
  millisecond precision, and is regenerable at any time. (boolean, optional, default `false`)
- `options.model_profile`: Which speech model answers, by the name this deployment gives it; this
  tool's description lists the names it offers. Omit for the default. A name outside that list is
  refused with ANALYSIS_PROFILE_UNSUPPORTED before any model is called, and the result's execution
  lineage reports the name used and the model that answered. (string | null, optional, default
  `null`)
- `execution`: The deadline for one transcription. (object, optional)
- `execution.timeout_seconds`: The most this transcription may take, in seconds, at most 3600.
  **Omit it** to let the server compute the deadline from how fast the chosen model has been on this
  machine for this much audio. A transcription predicted to need longer than the value given is
  refused at once with DEADLINE_TOO_SHORT, saying how many seconds of audio would fit, so extract a
  shorter piece. A deadline that expires returns DEADLINE_EXCEEDED, retryable. (integer | null,
  optional, default `null`)

#### Get back

- `data`: What was said, in the original video's own timeline. (object | null, required)
- `data.language`: The dominant language the model reported across the whole transcript, exactly as
  it reported it, or null when it reported none. A summary of the per-segment values rather than a
  substitute for them, and never synthesized from a hint. (string | null, required)
- `data.segment_count`: How many segments the transcript holds. Always equal to the length of
  segments — a result whose count disagreed with its list is refused rather than corrected — so a
  consumer can read the size of a stored transcript without loading it. (integer, required)
- `data.segments`: The transcript, in source order. **Validated ordered and non-overlapping**: each
  segment's start is at or after the previous segment's end, so a time index over a stored
  transcript needs no de-duplication. Silence is absent rather than represented, so the segments do
  not tile the range. **Empty is a valid successful answer**: audio with no detected speech is
  silence, not a failure. (object[], required)
- `data.segments[].segment_id`: Identifier for this segment **within this result**, stable across a
  replayed call. **Not globally unique** — the same value recurs in every transcript, so a primary
  key must be composite, for example the source, the tool contract, the idempotency key and this.
  (string, required)
- `data.segments[].text`: What was said in this segment. At most 1024 UTF-8 bytes, and a
  transcript's segments carry at most 512 KiB between them once JSON-escaped — a quote, a backslash
  or a control character costs more than one byte there — so that one result always fits the
  response ceiling. A reply past either is refused rather than shortened. (string, required)
- `data.segments[].language`: The language the model reported for **this segment**, as a BCP-47 tag,
  or null where it reported none. Per segment rather than per transcript so multilingual audio is
  representable, though a route that reports one language for the whole reply gives every segment
  the same value. (string | null, optional, default `null`)
- `data.segments[].confidence`: The model's own confidence for this segment, or null where it
  reports none. **Never synthesized**: a log-probability is not a calibrated confidence, so this
  stays null rather than carrying a rescaled guess. (number | null, optional, default `null`)
- `data.segments[].evidence`: What to cite when this segment is stored or reported. (object,
  required)
- `audio_artifact`: The submitted audio artifact, echoed in full, so a stored transcript is
  self-contained and its source range is readable without a second lookup. Null when the call failed
  before the artifact was verified — which is every refusal of an unknown or tampered one. (object |
  null, required)
- `audio_artifact.artifact_id`: Stable identifier for this artifact, derived from the source, the
  tool contract version, and the operation's inputs — so the same call over the same bytes names the
  same artifact, and a tool contract bump deliberately names a different one. (string, required)
- `audio_artifact.uri`: Where the bytes are, as `workspace://artifacts/<name>`, relative to the
  workspace directory you mounted. No host filesystem path is ever disclosed. (string, required)
- `audio_artifact.media_type`: The IANA media type of the bytes, such as audio/wav, image/jpeg or
  video/mp4. (string, required)
- `audio_artifact.size_bytes`: How many bytes the file holds, for a caller budgeting a read.
  (integer, required)
- `audio_artifact.sha256`: Checksum of the produced bytes, as sha256: followed by 64 lowercase
  hexadecimal characters. Note the prefix: a source's expected_sha256 carries none, because that one
  is a value you send and this one is a value you verify. (string, required)
- `audio_artifact.source_range`: Which part of the original source these bytes cover, in the
  source's own timeline. This is what correlates one artifact with another taken from the same
  source, and it is how audio and frames are lined up when neither carries the other's stream.
  (object, required)
- `audio_artifact.access_class`: Always "workspace": the bytes are reachable only through the
  workspace directory, and there is no download endpoint and no signed URL. ("workspace", optional,
  default `"workspace"`)
- `audio_artifact.immutable`: Always true. A published artifact is never rewritten, so its checksum
  stays valid and a repeated call under the same idempotency key returns this same reference. (true,
  optional, default `true`)
- `artifacts`: The WebVTT sidecar when publish_subtitles was set, otherwise empty. Its source_range
  is the audio artifact's own range. Publication is atomic, so a failure leaves nothing behind and
  no half-written file. (object[], optional)
- `execution`: How a hosted model produced this answer, so a stored observation stays re-derivable.
  Published as `provenance@1`. The model revision may be null, because a transcription route that
  reports no revision could otherwise be satisfied only by inventing a value, and the lineage states
  its reproducibility, so a consumer holding a `model_bound` result can tell that from the result
  itself. (object | null, required)
- `execution.contract_version`: The version of the **external** contract this reply was validated
  against, which moves independently of tool_contract: our tool version and the shape the endpoint
  answers in are separate facts. (string, required)
- `execution.tool_contract`: The tool and its contract version, as `name@x.y.z`. Store this on every
  row: it scopes idempotency replay and is hashed into artifact identifiers. (string, required)
- `execution.model`: Which model answered, as the reply named it rather than as the alias we asked
  for, so a gateway routing a capability to a specific model is visible here. (string, required)
- `execution.model_revision`: Which revision of it, or null where the route reports none. **Persist
  this on every vector row**: a revision change invalidates the embedding. Null is reported rather
  than a synthesized value, because a made-up revision is worse than an absent one for exactly the
  consumer who keys re-embedding on it. (string | null, required)
- `execution.model_profile`: The model profile this call used, by the name this deployment gives it,
  such as speech-to-text. Never a URL and never a raw model identifier. (string, required)
- `execution.configuration`: Which server configuration was in force, identified for support rather
  than for branching. (string, required)
- `execution.reproducibility`: Always "model_bound". **Never cache this answer as ground truth about
  the media**: the same call can answer differently if the model changes. No model-backed result may
  claim determinism, which is why this admits exactly one value. ("model_bound", required)
- `metrics`: What the run cost. There is **no bus_outcome and no pipeline block**: no GStreamer
  graph is built when the model is reached over the inference API. (object, required)

### `caption_image`

Describe frame or crop artifacts this server published, 1 to 64 per call, and get one description
per image in the order you submitted them. It takes artifacts rather than a source: pass frames from
sample_frames, crops from detect_objects, or a frame plus a detection's box as that image's region
to describe one object without publishing a crop. Every image must come from one video. **This is
the one tool here that can return partial**: when some images are described and some fail, the
result carries both the descriptions and an error, and each entry says which of the two it is — a
failed entry stays in place so your indexes still line up. A deadline keeps what was described: each
image not reached in time carries a retryable DEADLINE_EXCEEDED, so send only those again. A
cancellation loses the whole batch. The prompt is chosen from an approved profile by alias and no
raw prompt text is accepted. It publishes nothing. Models offered as options.model_profile:
image-captioning (default).

#### Pass

- `idempotency_key`: Your own name for one attempt, so that a retry returns the first attempt's
  recorded result instead of doing the work again. Reuse it with the same arguments to retry; reuse
  it with different arguments and the call is refused with IDEMPOTENCY_CONFLICT. Any string of 1 to
  256 characters is valid, and a UUID is a reasonable choice. (string, required)
- `images`: The frame or crop artifacts to describe, 1 to 64, in your order. Every image must come
  from one source: one call answers about one video. (object[], required)
- `images[].artifact_uri`: The image, as `workspace://artifacts/<name>`. Copy it unchanged from the
  artifact reference a producing call returned, such as a frame from sample_frames. (string,
  required)
- `images[].expected_sha256`: The artifact's checksum, as sha256: followed by 64 lowercase
  hexadecimal characters. **Note the prefix**: this is copied verbatim from an artifact's own
  sha256, unlike a source's expected_sha256, which carries none. (string, required)
- `images[].region`: Describe only this part of **this** image, normalized 0 to 1. Per-image rather
  than per-call, so one batch may mix whole frames and object regions: pass a detection's own box
  here to describe one object without publishing a crop. Omit for the whole image. Under
  frame-caption-v2, the default, the region is cut out of the image and only its pixels are sent, so
  every model describes exactly that part. Under frame-caption-v1 the image is not cropped and the
  region is an instruction over the whole frame, which a model may disregard. (object | null,
  optional, default `null`)
- `images[].region.x_min`: Left edge, 0 to 1, and never greater than x_max. (number, required)
- `images[].region.y_min`: Top edge, 0 to 1, and never greater than y_max. (number, required)
- `images[].region.x_max`: Right edge, 0 to 1, and never less than x_min. (number, required)
- `images[].region.y_max`: Bottom edge, 0 to 1, and never less than y_min. (number, required)
- `options`: How to describe. One prompt for the whole batch, so lineage is per call. (object,
  optional)
- `options.prompt_profile`: An installed, approved prompt alias: frame-caption-v2, the default, asks
  for one dense factual paragraph and cuts a region out of its image before sending it;
  frame-caption-v1 is the shorter original. One outside the approved set is refused with
  ANALYSIS_PROFILE_UNSUPPORTED before any model is called. It applies to every image in the batch:
  there is no per-image prompt, and **no raw prompt text is accepted** — a caller-supplied prompt
  would make the result unreproducible and would put prompt injection inside a governed tool. The
  alias, its version, and the checksum of the exact text come back in the result's lineage. (string,
  optional, default `"frame-caption-v2"`)
- `options.model_profile`: Which vision model answers, by the name this deployment gives it; this
  tool's description lists the names it offers. Omit for the default. A name outside that list is
  refused with ANALYSIS_PROFILE_UNSUPPORTED before any model is called, and the result's execution
  lineage reports the name used and the model that answered. (string | null, optional, default
  `null`)
- `execution`: The deadline for one batch. (object, optional)
- `execution.timeout_seconds`: The most this batch may take, in seconds, at most 3600. **Omit it**
  to let the server compute the deadline from how fast the chosen model has been on this machine for
  this many images. A batch predicted to need longer than the value given is refused at once with
  DEADLINE_TOO_SHORT, saying how many images would fit, rather than run and run out of time. When a
  deadline does expire, the images already described are kept and the result is partial; each image
  not reached carries DEADLINE_EXCEEDED, retryable, so send those again. (integer | null, optional,
  default `null`)

#### Get back

- `data`: The descriptions, per image, in the order they were submitted. (object | null, required)
- `data.image_count`: How many images were submitted, echoed back. (integer, required)
- `data.succeeded_count`: How many produced a description. At least one whenever data is present: a
  batch where none succeeded is reported as an error carrying no data. (integer, required)
- `data.failed_count`: How many did not. Zero on ok, and never equal to image_count, because that
  case is an error envelope rather than a partial one. (integer, required)
- `data.observations`: One entry per submitted image, **in submitted order and always the full
  length**, so a caller can index into their own list. A failed entry is present with status "error"
  rather than omitted — omitting it would silently shift every later index. (object[], required)
- `data.observations[].status`: Whether this image was described. "error" entries appear only in a
  partial result; a batch where none succeeded is an error envelope carrying no data at all. ("ok" |
  "error", required)
- `data.observations[].error`: Why this image failed, or null when it succeeded. The same shape as
  the envelope's error, so a caller can retry only the retryable ones in a later batch — under a new
  idempotency key, because one key covers the whole call. (object | null, optional, default `null`)
- `data.observations[].observation_id`: Identifier for this observation **within this result only**,
  stable across a replayed call, and derived from the image's position so it does not move when
  another image fails. What a timeline entry or a summary claim cites. Not globally unique —
  obs_0001 recurs in every result, so a stored row needs the source, the tool contract, and the
  idempotency key alongside it. Null on a failed entry. (string | null, optional, default `null`)
- `data.observations[].description`: The description text. Validated to carry no inline media: a
  data URI is refused, so a model cannot smuggle bytes into a field meant for prose. **This is the
  field to embed.** Null on a failed entry. (string | null, optional, default `null`)
- `data.observations[].confidence`: The model's own confidence, or null when it reports none — which
  is the usual case for a captioning model, and always the case over this route. **Never
  synthesized**: a number invented here would read exactly like one the model produced. (number |
  null, optional, default `null`)
- `data.observations[].region`: The part of the image this describes, echoed back, or null for the
  whole image. Persist it so a stored observation records what it was about rather than leaving a
  reader to assume the frame. (object | null, optional, default `null`)
- `data.observations[].frame_artifact`: The submitted artifact, echoed in full from the record this
  server wrote when it was published, so a stored observation is self-contained. **Present even on a
  failed entry.** (object, required)
- `data.observations[].evidence`: What to cite when this observation is stored or reported,
  validated to cite this entry's own frame: the artifact identifier must match and the timestamp
  must equal that artifact's source_range.start_ns, so a description can never be attributed to a
  frame it did not come from. Null on a failed entry. (object | null, optional, default `null`)
- `artifacts`: Always empty. This tool publishes nothing: it describes artifacts another tool
  published and returns the descriptions inline. (object[], optional)
- `execution`: Which model and which prompt produced these descriptions, and that the answer is
  model-bound. One model and one prompt per call, so this is per batch rather than per observation.
  Null only when the call failed before a prompt profile was resolved, which is the one thing
  lineage here cannot name without inventing a checksum. (object | null, required)
- `execution.contract_version`: Which reading of the endpoint's reply produced this, as
  route@revision. **Not the endpoint's own version**, which it does not publish: it names the route
  and the reply shape this server requires, and it moves when those rules change. (string, required)
- `execution.tool_contract`: The tool and its contract version, as `name@x.y.z`. Caller-visible
  rather than bookkeeping: it scopes idempotency replay, and a prompt change bumps it. (string,
  required)
- `execution.model`: Which model answered, as the reply itself named it rather than the capability
  that was asked for — so a gateway routing to another model is visible here. (string, required)
- `execution.model_revision`: Which build of that model answered. **Persist this on every vector
  row**: a revision change invalidates an embedding. As fine as the reply allows, which on a route
  reporting no build identity is the model identity itself — never a synthesized placeholder.
  (string, required)
- `execution.model_profile`: The model profile that was asked for, by the name this deployment gives
  it, such as image-captioning. Never a URL and never a raw model identifier, which is reported
  above as what answered. (string, required)
- `execution.prompt_profile`: The approved prompt alias used, which applied to every image in the
  call. No raw prompt text is ever accepted, so this plus the version and checksum below is the
  whole record of what the model was asked. (string, required)
- `execution.prompt_profile_version`: The prompt's version. A prompt change changes the text, so it
  invalidates an embedding as surely as a model change does. (string, required)
- `execution.prompt_profile_sha256`: Checksum of the exact prompt text, as sha256: followed by 64
  lowercase hexadecimal characters. It covers every text the profile can send, so it changes when
  the whole-image instruction or the region instruction does. (string, required)
- `execution.reproducibility`: Always "model_bound". A model produced this text, so the same call
  can answer differently — never cache a description as though it were a fact about the source.
  ("model_bound", optional, default `"model_bound"`)
- `metrics`: What the run cost. For your logs rather than your logic. (object, required)

<!-- END GENERATED TOOL REFERENCE -->

The four local-model tools are described by hand below, because none is served by a bare
`python -m media_mcp`: `detect_objects`, `run_frame_ocr` and `track_objects` need a configured model cache and
`detect_video_events` needs an installed analysis profile as well. A server without those
advertises no schema to read, so nothing
generates their sections. `transcribe_audio` and `caption_image` are equally absent from a bare server and
are nonetheless generated above, because the export step configures a placeholder endpoint for them — the
difference is what the generator can stand up, not what a default deployment offers.

### `detect_video_events`

`experimental`, and the shape of its evidence is worth knowing before you size any risk on it.
`tests/integration/test_example_cooccurrence.py` runs a real profile over real video in the pinned
runtime, so loading a model, analysing at the profile's own rate, filtering to its labels, and tearing
the pipeline down are all evidenced. **What no test travelling with this kit shows is an event actually
firing on real video**, because no fixture here holds the pair the shipped example looks for — that path
is proven against synthetic frames only. And none of it says a reported event is *correct*: no profile here has
been evaluated against labelled media, so do not put a number on accuracy.

**Use it to** find moments that a pre-installed *analysis profile* was built to recognise. A profile is a
package naming the model, its thresholds, its label vocabulary and its event vocabulary, installed by
whoever runs the server. **A default server has none, so this tool is absent from its tool list** —
[Installing an Analysis Profile](analysis-profiles.md) is how one is written and installed, with a
worked package you can run.

**Pass** an idempotency key, the profile's `analysis_profile_id` and its exact
`analysis_profile_version`, and a `source_range`, which is required here because this tool cannot look up
the duration itself.

**Get back** a list of events, each with a type, a timestamp, a confidence and often a thumbnail
artifact. An empty list is a real answer.

**Worth knowing.** You cannot supply a model, a threshold or any tuning. You pick an installed profile by
name and version, and an unknown one is refused before any video is read. `confidence` is how sure the
detector is that it saw the thing, not the chance that something happened. What an event *means* is the
profile's to define and yours to read from it: a profile reporting shot-like moments at a basketball rim
is not reporting scored baskets, and a well-written one says so rather than leaving you to assume. At
most 256 events come back, and a
range holding more is refused with `UNSUPPORTED_MEDIA` rather than answered with a shortened list you
could not tell from a complete one — ask again over a shorter `source_range`. Nothing is published when
that happens, so no thumbnail from the refused call reaches your workspace. A source the tool cannot
position before the range start, or before an event's time for its thumbnail, without losing frames is
also `UNSUPPORTED_MEDIA`, and a shorter range does not help with that one. Neither does it help with a
source whose decoded timestamps break inside the range, one repeating or going backwards, which is
`UNSUPPORTED_MEDIA` too rather than an analysis across the gap.

### `detect_objects`

`implemented`, mechanics only: nothing here says a reported label is correct.

**Use it to** ask what a model sees in frames you already have. Call `sample_frames` first and pass the
artifact references it returned — this tool takes **published artifacts, not a source**, so a
`workspace://inputs/...` URI is refused.

**Pass** one to thirty-two images, each as the `artifact_uri` and the `sha256` a producing call handed
you (note the `sha256:` prefix, unlike a source's bare digest), plus an installed
`detection_profile_id` and its `detection_profile_version`. Which profiles a server has installed is an
operator's choice; the one this repository commits is `coco-detection-v1`, version 1, over the eighty
COCO classes. It is AGPL-3.0, so it is not in the default bundle and is installed only on request
(`make prepare-models MODELS=ultralytics`, or the top-level installer's `IMF_YOLO=1`). Optionally a
`min_confidence` to thin the reply, and `publish_crops` to get a JPEG of each detection as its own artifact.

**Get back** one entry per image in the order you submitted them, each with the instant in the original
video it came from, its pixel size, and its detections — label, class id, confidence, and a box as
fractions of the image, ordered by descending confidence. Plus blocks recording which model and container
produced the answer.

**Worth knowing.** The timestamp is read from what the artifact **recorded at publication**, never from
your request, which is what makes a detection locatable on the video timeline rather than only inside a
file. Every image in one call must come from the same video: a mixed set is `SOURCE_SET_INCONSISTENT`
before any model work. `min_confidence` filters the reply and never changes what the model did —
`model.threshold` reports the model's own floor, so a sparse answer stays explicable. An empty list means
the model looked and found nothing. At most 256 detections per image, and an image holding more is refused
with `UNSUPPORTED_MEDIA` rather than answered with a shortened list you could not tell from a complete
one. Crops are all-or-nothing: if one cannot be cut, none is published. Because a model is involved the
reply marks itself `model_bound` rather than deterministic.

**Two things about the vocabulary and the lineage, because both are caller-visible.** A label is spelled
the way the runtime spells it, and for `coco-detection-v1` that is **not** canonical COCO: DL Streamer
splits the network's embedded label string on spaces, so fifteen of the eighty arrive underscored —
`traffic_light`, `cell_phone`, `hair_drier`. Match on the profile's own label set rather than on a COCO
list you brought. And in the `model` block, `model_proc_sha256`, `input_width` and `input_height` are
**nullable**: a profile whose post-processing is embedded in the network file declares no separate
description file and may accept the image at its own size. `post_processing` says which of the two
produced the result, `model_proc` or `embedded_metadata`, and the contract **refuses a lineage where the
two disagree** — a `model_proc` result always carries its checksum, an `embedded_metadata` one never does,
and the two input dimensions are null together or set together, so you can branch on `post_processing`
without defending against a contradiction. `profile_version` travels beside `profile_id`, because a
profile's identity is the pair and a stored detection otherwise cannot tell one version from the next —
nothing is unrecorded, because that metadata lives inside the network file the `network_sha256` covers.

### `run_frame_ocr`

`in-progress`, mechanics only: nothing here says a read is correct. Its reads have been looked at only
on basketball footage.

**Use it to** read text where you already know it sits: a score overlay's lines, a sign, a number on a
tracked person. You name the regions, as boxes in fractions of the decoded frame, and the instants, as
source timestamps in nanoseconds. It never searches for text and never interprets what it reads, so
parsing a score or matching a number to a roster stays yours.

**Pass** an idempotency key, a `source` as `list_workspace_inputs` gives it, and `options`: an installed
`recognition_profile_id` with its exact `recognition_profile_version`, a `mode`, and 1 to 256 strictly
increasing `instants`, each with 1 to 64 `regions` under your own `region_id` (4,096 regions in all). This
repository commits two recognition profiles, each at version 1: `text-recognition-v1`, PaddleOCR's
PP-OCRv4 Chinese recogniser, whose alphabet holds Latin letters, digits and punctuation besides
Chinese, and `text-recognition-digits-v1`, a PP-OCRv5 head reduced to the ten digits, which serves
`digits` mode only.

**Get back** one entry per instant and one per region, in your order. Each instant carries the timestamp
you asked for and the timestamp of the frame actually read, which is the first decoded frame at or after
it and so never earlier; store the second. Each region is `read`, with its text, a confidence per
character and the lowest of those as the read's confidence, or `no_text`, or, in digits mode,
`not_digits`. A `lineage` block names the profile and version, the network, weights and alphabet
checksums, the decoder, the recogniser's input size and the canvas fill.

**Two modes.** `text` returns the text exactly as decoded, spaces included, with nothing trimmed:
`Guest: 5` arrives with its space. `digits` reads numbers, a single digit included, and reports a region
whose best reading holds anything else as `not_digits` rather than the digits around it, so a letter
never becomes a digit.

**Worth knowing.**

- **Draw boxes tight, and read a score overlay's lines in text mode.** Blank space beside the text tends
  to read as an extra symbol, which digits mode then refuses, and with `text-recognition-v1` a lone 0
  often reads as the letter o. On one development game's overlay, the whole lines read correctly at
  every sampled instant in text mode, while boxes holding only the score digits did worse in either
  mode. That is one clip, not an accuracy figure.
- **A refused request is refused whole, never shortened.** The source is admitted as `sample_frames`
  admits one, before anything is decoded: a container other than MP4/QuickTime, a first video stream
  that is not H.264, a source that is not seekable, or one past 1920x1080 or 60 frames a second is
  `UNSUPPORTED_MEDIA`, and one longer than 15 minutes is `SOURCE_LIMIT_EXCEEDED`. `UNSUPPORTED_MEDIA`
  also covers a region holding no whole pixel once converted, a region too small for the recogniser to
  read at all (with `text-recognition-v1`, a one-pixel-tall strip four pixels wide or narrower),
  regions holding more than 67,108,864
  pixels between them, a reply over its character bound, a source whose decoded timestamps repeat or go
  backwards, and a source that cannot be positioned before an instant without losing the frames
  there. An instant no frame reaches before the source ends is
  `FRAME_NOT_FOUND`.
- **The profile is checked before the video is read.** An uninstalled identifier or version, or a profile
  that cannot read the requested mode, is `ANALYSIS_PROFILE_UNSUPPORTED` with nothing opened: digits
  mode needs every digit in the alphabet, text mode needs more than digits, and the profile must name the
  `ie` pre-processing backend. A recogniser that fails mid-run is `MODEL_PROFILE_UNAVAILABLE`, because
  that stage reads no media. A
  recogniser output that disagrees with its profile is `MODEL_PROFILE_UNAVAILABLE`.
- **It publishes nothing**, so it is annotated read-only. A call is still recorded under its idempotency
  key, and a repeat with the same arguments returns the same result.
- **Reads are `model_bound`.** Compare them only between results naming the same profile, version,
  weights and alphabet. A confidence is the recogniser's, not the chance the read is right, so calibrate
  any threshold on your own footage.

The exact field list is the advertised schema: ask your client for `run_frame_ocr`'s, because the
generated block above cannot carry a tool that only a model cache registers.

### `track_objects`

`in-progress`, mechanics only: nothing here says a track is correct. Its quality has been looked at
only on basketball footage, and the tracker's default parameters were tuned on one window of one game
(`pipelines/tracker.py` says which), so expect to judge both on your own video. One call covers at most
8 seconds, a bound derived from the 1 MiB reply ceiling; tile longer stretches across calls.

**Use it to** follow people through a short stretch of video: who is where in each frame, which boxes
belong to one person, and how the camera moved. Linking a person across two calls, naming anyone, and
anything about teams stay yours.

**Pass** an idempotency key, a `source` as `list_workspace_inputs` gives it, and `options`: an installed
`detection_profile_id` and `reid_profile_id`, each with its exact version, and a `source_range` of at
most 8 seconds. The committed profiles are `person-pose-v1`, version 1, a pose detector, and
`person-reid-v1`, version 1, a re-identification model. Optional: up to four `keypoint_ranges`
totalling at most 0.5 s, where all 17 body keypoints are wanted, or instead `torso_every_frames`, a
stride of at least 3 for the four torso points on every `n`-th analysed frame of the whole range;
`appearance` set to false to leave out the appearance vectors; and up to eight
`camera_motion_exclusions`, regions such as a score overlay that the camera-motion estimate ignores.
Asking for both keypoint ranges and a torso stride is refused as an invalid request.

**Get back** one tracklet per person the tracker followed, numbered from 1 within this reply only. Each
carries its samples as columns: the source timestamp in nanoseconds of every analysed frame it was seen
in, and its box in fractions of the frame. A tracklet also carries a torso colour summary, its int8
appearance vectors unless you turned them off, and keypoints for its samples inside your keypoint
ranges. With a torso stride it carries `torso` instead, null otherwise: columns like its samples, one
entry for each of its samples on an analysed frame whose index, counted from 0 at the range's first
analysed frame, is a multiple of the stride, each entry holding COCO points 5, 6, 11 and 12 (left and
right shoulder, left and right hip) in that order. The points are the model's output with their
confidences, except that a point placed outside the frame is clamped to the nearest edge, 0 or 1, with
its confidence unchanged; which to trust is yours to decide. Beside the tracklets: the camera motion
from each analysed frame to the next, as an affine in the same fractions, or null where it could
not be estimated; how many frames were analysed; the range
they actually span; and a `lineage` block naming both models by the exact weights that ran, and the
tracker.

**Worth knowing.**

- **Frames are analysed at their own timestamps, at most 30 a second.** A faster source is thinned
  rather than resampled, so every timestamp is one the source has, and a range inside the source starts
  at its first frame at or after your start, never earlier.
- **Tracklets do not cross calls, and that is what makes calls tile.** Each covers samples of its own
  range only, so two adjacent calls never claim one instant for one person; a gap of a frame or two at
  the boundary is yours to bridge, with the appearance vectors and the camera motion.
- **Appearance vectors are tracking evidence, not an embedding.** Compare them only between replies
  whose `lineage.reid` matches on profile id, version and `sha256`. A deployment may replace the stock
  re-ID weights with other admitted ones; `demo_asset_id` then names them and `sha256` is theirs, and
  vectors from the stock weights do not compare with them. A caller cannot choose this. The tool is
  meant to work on any footage with the stock weights, so a replacement trained on the footage being
  tracked is for comparison work, never a supported configuration.
- **The colour summary averages only clean views of the torso**: someone standing, ankles in view, not
  cut off by the frame edge. `sample_count` says how many samples contributed, and colour is null when
  none did. It is measured on every third analysed frame by default, and it never changes a track,
  because the tracker does not use colour.
- **A refused request is refused whole, never shortened.** More tracklets, samples, keypoint samples
  or torso samples than one reply carries, a reply over the response ceiling, or a frame width that is not a multiple of
  4 is `UNSUPPORTED_MEDIA`; retry over a shorter range. So is a source the tool cannot position before
  the range start without losing frames, or one whose decoded timestamps repeat or go backwards inside
  the range, and no retry changes either. A range with no frame of the source in it is
  `FRAME_NOT_FOUND`. An uninstalled profile is `ANALYSIS_PROFILE_UNSUPPORTED` before anything is
  opened, and model bytes that no longer match their profile, or a replacement re-ID model that does
  not, are `MODEL_PROFILE_UNAVAILABLE` before any pipeline.
- **It publishes nothing**, so it is annotated read-only. A call is still recorded under its idempotency
  key, and a repeat with the same arguments returns the same result.
- **Tracks are `model_bound`.** Store them beside their `lineage`: a model or tracker change invalidates
  both.

The exact field list is the advertised schema: ask your client for `track_objects`', because the
generated block above cannot carry a tool that only a model cache registers.

## When Something Goes Wrong

Branch on `error.code`. `error.category` names the stage that failed and is only a rough hint, because
one code arrives with different categories from different tools. Every error also carries a `retryable`
flag and a message safe to show a user.

These can come back from any tool:

| Code | Retry? | Means |
|---|---|---|
| `SOURCE_UNAVAILABLE` | no | Wrong workspace, a file outside `inputs`, or an artifact used as a source. It is deliberately vague, so nobody can probe for which files exist |
| `SOURCE_NOT_FOUND` | no | The path is inside your workspace and nothing is there |
| `SOURCE_CHECKSUM_MISMATCH` | no | The fingerprint you sent does not match the file |
| `SOURCE_LIMIT_EXCEEDED` | no | The file is too large, or too long for the tool you called |
| `CAPACITY_EXCEEDED` | yes | Another media job holds the slot. Not recorded against your idempotency key, so the same key may be retried |
| `DEADLINE_EXCEEDED` | yes | Your `timeout_seconds` ran out |
| `DEADLINE_TOO_SHORT` | no | `caption_image` or `transcribe_audio` only: the call is predicted to need longer than your `timeout_seconds` or the server's ceiling, and was refused before any work. The message says how much would fit; send less or allow more, under a new key |
| `IDEMPOTENCY_CONFLICT` | no | You reused a key with different arguments |

The rest depend on the media or the model: `UNSUPPORTED_MEDIA` for a format or a range a tool cannot
serve, including a source that `sample_frames`, a `keyframe` `clip_video`, `detect_video_events`,
`track_objects` or `run_frame_ocr` cannot position before the time you asked for without losing the
frames there (a B-frame stream reordered by more than two seconds), `NO_VIDEO_STREAM` and
`NO_AUDIO_STREAM` for a missing track, `MEDIA_CORRUPT`, `FRAME_NOT_FOUND`,
`ARTIFACT_WRITE_FAILED`, `SOURCE_SET_INCONSISTENT`, and `MODEL_PROFILE_UNAVAILABLE` and
`ANALYSIS_PROFILE_UNSUPPORTED` where a profile is named — the two local-model tools by identifier and
version, `caption_image` by prompt alias, and `caption_image` and `transcribe_audio` by model name in
`options.model_profile`, with the names on offer in the message. `transcribe_audio` and `caption_image` add the four that
describe the hosted service rather than your media — `EXTERNAL_UNAVAILABLE`, `EXTERNAL_RATE_LIMITED`,
`EXTERNAL_CONTRACT_INVALID`, and `MODEL_POLICY_DENIED` — all with `category: "external"`, and the first
two retryable. Note what is *not* there: audio nobody spoke in comes back `ok` with an empty transcript,
not as a failure. And on a `partial` from `caption_image` those same four can arrive **inside** the reply,
one per failed image, with the envelope repeating the first of them — the per-image ones are what tell you
which images to send again. So can `DEADLINE_EXCEEDED`, on each image the batch did not reach in time.
[Failure Code Registry](error-codes.md) explains each one, and no code outside it can reach you.

Cancellation is not an error code. A cancelled job records what happened, publishes no half-written
file, and reports `status: "cancelled"` with no code at all.

## Where the Exact Field List Lives

**The authority on every field, type, default and bound is the schema each tool advertises over MCP.**
The SDK builds each input schema from the handler's signature and each output schema from its result
model, then validates every reply against it, so it cannot disagree with the code. The block above is
generated from it and bounded to one level deep; the schema itself has no such bound.

**Your own MCP client already receives it** in the `tools/list` reply, so read it from there — every
field, its minimum and maximum, `additionalProperties: false`, and these same descriptions. Generate
your client types from what a running server advertises rather than transcribing this page. Read it from
the deployment you will actually call, because which tools exist is a property of how that server was
configured.

Regenerate the block above with `make export-schemas` after changing a contract. A contract test fails
when it drifts, so a schema change that skips the regeneration does not reach a commit quietly.

Two things nearby are **not** what you are looking for. The documents under
[`contracts/media-mcp/`](../../../../contracts/media-mcp) at the repository root are the shared
building blocks, such as the artifact reference, the error, and the time range, sealed per version so a
shape cannot change without its version changing; no per-tool request or result lives there, and
[its README](../../../../contracts/media-mcp/README.md) says what those documents do and do not
guarantee. And
the Python models under `src/media_mcp/contracts/` are what both of the above are generated from, so
read them when you want the reasoning as well as the shape: each field's docstring says why it is that
way.

| You want | Read |
|---|---|
| one real request and reply, end to end | [Your First Tool Call](first-tool-call.md) |
| every failure code in detail | [Failure Code Registry](error-codes.md) |
| the frozen limits on size, duration and format | [Tool Contract Semantics](contract-semantics.md#media-operating-envelope) |
| how to run the server and connect a client | [Try It Locally](setup.md) |
| why `detect_video_events` is missing, and how to install a profile | [Installing an Analysis Profile](analysis-profiles.md) |
| which transports work today | [Transport](transport.md) |
| what a word means | [Glossary](glossary.md) |
