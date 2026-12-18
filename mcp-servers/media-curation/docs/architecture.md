# Architecture

This page describes the **media-curation MCP server only**: what it owns, what it deliberately does
not, and how a job runs from the first call to a final status. For the tools, plans and settings,
see the [README](../README.md).

media-curation turns "make this video searchable" into one request. A caller starts a job and polls
it by id. The server runs the job in the background: it calls media-processing to derive a video's
frames, objects, captions and speech, and calls video-curation-search's `index_chunk` to index the
results. **No derived result passes through the calling model**, so the agent's work stays the same
whatever the length of the video.

## Why it exists

Indexing a video takes several steps: sample frames, optionally detect objects, caption each frame,
transcribe speech, and write the results to the search index. If the calling agent drives these steps
itself, it must read every media-processing reply and write it back out as a bundle for `index_chunk`.
Those replies are large and grow with the length of the media, which strains the model's context,
slows the run, and risks a model call that stalls or times out while it writes a large tool argument.

media-curation moves that copying into a server. The agent makes one call to start a job and a few
small calls to check it, and the amount the model reads and writes stays the same whatever the length
of the video.

## Topology

```text
              ┌─────────────────────────────────────┐
              │          calling AI agent           │
              │  start_curation, get_curation_job,  │
              │  cancel_curation_job, list plans    │
              └──────────────────┬──────────────────┘
                                 │ MCP (Streamable HTTP, stateless)
                                 ▼
   ┌──────────────────────────────────────────────────────────────┐
   │                  media-curation (this server)                │
   │                                                              │
   │   tools ──▶ job store ◀── worker ──▶ pipeline                │
   │             (PostgreSQL)  (claims,   (probe, sample, detect, │
   │                           lease)      caption, speech, index)│
   │                                                              │
   │   /mcp   +   GET /health                                     │
   └───────┬──────────────────────────┬───────────────────┬───────┘
           │ psycopg                  │ MCP               │ MCP
           ▼                          ▼                   ▼
   ┌────────────────┐     ┌────────────────────┐   ┌────────────────────────┐
   │ PostgreSQL     │     │ media-processing   │   │ video-curation-search  │
   │ schema         │     │ probe_video        │   │ index_chunk            │
   │ "curation"     │     │ sample_frames      │   │ (only this tool)       │
   │ (bookkeeping)  │     │ detect_objects     │   └───────────┬────────────┘
   └────────────────┘     │ caption_image      │               │
                          │ extract_audio      │               ▼
                          │ transcribe_audio   │        search index
                          └────────────────────┘        (pgvector)
```

Three properties define the design:

- **It is the only server that calls both of the others.** media-processing never calls search, and
  search never calls media-processing. media-curation reaches each over MCP HTTP and imports neither,
  so the three can be built and deployed separately.
- **It indexes only through `index_chunk`.** It never writes to search's tables. Everything search
  validates, embeds and stores, it does so on its own terms.
- **It stores bookkeeping only.** A job row holds what was asked, how far it got and what failed.
  Captions, detections and transcripts exist only in the search index.

## Package layout

All code is in `src/curation/`:

| Module | Responsibility |
|---|---|
| `server.py` | The FastMCP app: the four tools, `/health`, and the startup and shutdown sequence |
| `contracts.py` | Argument types and result models the tools publish |
| `plan.py` | The plan model, the named presets, validation, and the plan digest |
| `jobs.py` | The job store: create, claim, progress, finish, cancel, and the schema baseline |
| `worker.py` | The background loop that claims jobs, holds their lease, and decides final status |
| `pipeline.py` | One job's work: probing, windows, stages, indexing |
| `bundles.py` | Builds `index_chunk` bundles from media-processing results |
| `upstream.py` | MCP client for both servers, retries, idempotency keys |
| `limits.py` | The bounds of both servers, restated |
| `config.py` | Settings, from environment variables first |

The schema is `sql/schema.sql`. The container runs `uvicorn curation.server:app` on port 8000.

## Life of a job

```text
 agent                 tools / store               worker                    pipeline
   │  start_curation       │                          │                          │
   │──────────────────────▶│ validate plan            │                          │
   │                       │ INSERT job (queued)      │                          │
   │                       │ wake worker ────────────▶│                          │
   │◀──────────────────────│ return job_id            │                          │
   │                       │                          │ claim oldest queued job  │
   │                       │                          │ (running + lease)        │
   │                       │                          │─── run ─────────────────▶│
   │  get_curation_job     │                          │                          │ probe, windows,
   │──────────────────────▶│ read the row             │ heartbeat renews lease   │ speech, index;
   │◀──────────────────────│ status + progress        │                          │ each unit saved
   │                       │                          │◀── done / error ─────────│
   │                       │                          │ decide final status      │
   │                       │◀─────────────────────────│ finish (terminal)        │
```

1. **Start.** `start_curation` resolves the plan (a preset name or a plan object), inserts a `queued`
   row, wakes the worker and returns the `job_id` at once. If an active job already does the same
   work, it returns that job with `deduplicated: true` instead (see Deduplication below).
2. **Claim.** The worker takes the oldest queued job, or a running one whose lease lapsed, and sets
   it `running` with a lease.
3. **Run.** The pipeline works through the job's units while a heartbeat keeps the lease alive.
4. **Finish.** When the pipeline returns, the worker decides the final status from the job's counters
   and writes it, releasing the lease.
5. **Follow.** `get_curation_job` only reads the row. Nothing the agent does speeds the job up.

The server never polls media-processing. Each media call is a request that waits for its reply, and
the job ends when it has no steps left.

## The pipeline

A job is a fixed list of steps. The list is known once the source is probed.

```text
 0. list media-processing's tools (if the plan detects): without detect_objects, drop the
    detect step and the region captions, with a warning (fatal when nothing is left to run)
 1. probe_video            identity, duration, seekable, streams
 2. extract_audio once, split into pieces (if the plan has a transcript)
 3. side by side, each side one unit at a time:
      speech, one unit per piece:   transcribe_audio -> index_chunk
      frames (if the plan has frames), one unit per window of up to 128 frames:
        sample_frames -> detect_objects (if planned) -> caption_image -> index_chunk
 4. both sides done: decide the final status
```

The speech runs beside the frames because transcription takes a few seconds and captioning takes
most of a job, so a transcript is searchable within seconds of the start rather than at the end.
The order of step 2 follows media-processing's gates, which refuse rather than queue a call that
finds them full. `extract_audio`, `sample_frames` and `detect_objects` share the media gate
(`MEDIA_MCP_MEDIA_CAPACITY`, 1 by default), while `caption_image` and `transcribe_audio` each have
a bound of their own. With the audio extracted first, the frames side holds the media gate and the
caption gate in turn, the speech side holds only the transcription gate, and no two calls of one
job meet at a gate. A contract test holds each tool to the gate the job assumes.

A failed unit on one side is recorded and the side goes on, as does the other. An exception that
is not a unit's failure, such as a lost lease, stops the other side at once, so nothing calls
upstream after it.

### Probing

`probe_video` establishes the source's verified identity and duration. The job fails with a
`fatal_error` if the source cannot be probed, is not seekable, has no video for a frames plan, or runs
over 15 minutes. The plan's range fails it too: a range past the source's end, a range that is empty,
or no `range.end_ns` for a container that declares no duration.

### Frame windows

In interval mode a window is a whole number of intervals holding at most 128 frames, so the windows
tile the range on one grid and no frame is sampled twice. In keyframe mode a window is the plan's
`keyframe_window_ns` (60 s by default). The plan model floors both so one plan cannot make unbounded
work: `interval_ns` at least 33,333,334 (30 frames a second) and `keyframe_window_ns` at least 1 s, which
over a 15 minute source is at most 27,000 interval frames or 900 keyframe windows; `range.end_ns` is capped at 15
minutes for a container that declares no duration. Within one window the stages run in this order:

| Stage | Tool | Batching |
|---|---|---|
| Sample | `sample_frames` | one call per window |
| Detect (optional) | `detect_objects` | `detect.images_per_call` images per call (32 by default) |
| Caption (optional) | `caption_image` | `caption.images_per_call` images per call (64 by default); a frame and its regions always share one call |
| Index | `index_chunk` | at most 30 bundles per call |

With regions on, each frame is captioned together with its most confident detections (8 by
default). A frame never splits across caption calls, because a frame bundle carries exactly one
caption result.

### Bundles

`bundles.py` builds one bundle per moment: a frame bundle carries the sampled frame, its caption
and its detections, and a transcript bundle carries one segment. Search requires each result cut to
the moment's own image, so a caption result keeps only that image's observations and a detection
result only that image's entry and the crops it names. A result that failed upstream is passed
through whole, so search records the moment as `upstream_failed` rather than indexing it without the
text it should have carried. A bundle over search's 128 KiB limit is not sent and counts as failed
on its own.

### Speech

`extract_audio` runs once for the whole range and returns pieces of `piece_duration_ns` (30 s by
default). Each piece is transcribed in its own unit, and each segment becomes one bundle. A source
with no audio records a warning, and so does speech that ends more than a second before the range
does: the pieces that came back are indexed, and the warning says how far they reach. A failed
extraction records an error and ends the speech stage, and the frames still run.

### Frames the video does not have

A container can declare more time than its video track holds, for example because the audio runs
longer. Upstream fails a whole `sample_frames` call for a frame it cannot supply, so the job treats
the two modes differently:

- **Interval mode.** The failure means the video ended before a target. The job first retries with
  one fewer target, then bisects to find how many targets exist, samples those, and records a
  warning. Any later windows are skipped without calling upstream. A window with no frame at all is
  empty, not failed.
- **Keyframe mode.** The failure means the window holds no codec access point, so the window is
  recorded as empty with a warning.

Neither case marks the job `partial`. Any other failure still does.

## Job store and data model

Jobs live in the `curation` schema of a PostgreSQL database, in one table, `curation.job`.
The schema is created at startup in one transaction, under an advisory lock, and its SHA-256 is
recorded in `curation.schema_baseline`. A differing checksum stops the server, because a schema
change means dropping the `curation` schema so it is recreated. Search's tables are not touched.

| Column group | Holds |
|---|---|
| Request | `tenant`, `classification`, `source_uri`, `source_sha256`, `plan`, `plan_hash` |
| State | `status`, `cancel_requested`, `lease_owner`, `lease_until`, timestamps |
| Source | `content_id`, `duration_ns`, set once the source is probed |
| Progress | `totals` per stage, `completed_units`, and `indexed`, `skipped`, `failed` counts |
| Problems | the first failures in full (`errors`, capped), `error_count`, `error_kinds`, `warnings`, `fatal_error` |

`status` is one of `queued`, `running`, `succeeded`, `partial`, `failed`, `cancelled`. A constraint
ties it to `finished_at`: a job has a finish time exactly when it is no longer queued or running.

### Progress is saved per unit

A unit is one frame window or one audio piece. When a unit finishes, a single `UPDATE` appends it to
`completed_units` and adds its counts and errors to the job. Because that is one write, a job
resumed after a restart skips finished units and counts nothing twice. A unit interrupted midway runs
again from its start. Replaying is safe: media-processing replays a recorded result under an unchanged
idempotency key, and search replaces a moment that already exists.

### Deduplication

A unique index allows at most one active (`queued` or `running`) job per tenant, source checksum,
plan digest and classification. A repeated start returns the active job with `deduplicated: true`.
Once a job reaches a final status, the same request creates a new job.

### What is stored, and what is not

Error detail is bounded on purpose. A job keeps the first 20 failures in full
(`CURATION_MAX_RECORDED_ERRORS`) and counts every failure by `"<stage>:<code>"` in `error_kinds`, so
a kind beyond the cap is still visible. Warnings are capped the same way. The status reply therefore
stays small. The server never deletes job rows.

## The worker, leases and cancellation

The worker runs inside the server process.

- **Claiming.** The worker loop looks for work every 2 seconds (`CURATION_POLL_INTERVAL_S`), or at
  once when `start_curation` wakes it. It claims with `FOR UPDATE SKIP LOCKED`, so several replicas
  can share one table without taking the same job. Each replica runs one job at a time by default
  (`CURATION_MAX_CONCURRENT_JOBS`), because the captioning model is the slowest stage and more jobs
  mostly queue upstream.
- **Lease.** A claimed job carries a lease of 120 seconds (`CURATION_LEASE_S`). A heartbeat renews it
  every third of that, about 40 seconds. Every write the worker makes is conditioned on still holding
  the lease, so a worker that stalled and was replaced cannot overwrite the new worker's progress. A
  worker that finds its lease lost stops without finishing the job.
- **Resume.** If the server stops, running jobs are abandoned, not failed. Their leases lapse, and
  the next claim, by this server after a restart or by another replica, resumes each from its last
  completed unit.
- **Cancel.** `cancel_curation_job` cancels a queued job at once. For a running job it sets
  `cancel_requested`, and the pipeline checks before the audio extraction, and on each side before
  each frame window or audio piece. The units in progress on both sides run to completion and are
  recorded first, so on a slow model a cancel can take as long as one window. Moments already
  indexed stay searchable, and search's `delete_content` with the `job_id` removes them.

## Final status

The worker decides the status once, when the pipeline returns, from the counters the job kept:

| Status | When |
|---|---|
| `cancelled` | A cancel was requested and the pipeline stopped |
| `failed` | A fatal error stopped the job, or nothing was indexed |
| `partial` | There were errors or failed moments, and at least one moment was indexed |
| `succeeded` | At least one moment was indexed, with no errors and no failed moments |

A job that indexes nothing ends `failed` even when it records no error, because nothing it was asked
to make searchable is. That covers a source whose video yields no frame at all, and also a video
whose every moment was skipped as having no text. Otherwise warnings alone, such as a source with no
audio or a window shortened because the video ends early, never lower the status. An unexpected
exception inside the pipeline is recorded as a fatal error with code `INTERNAL`, so a job is never
lost without a status.

## Calling the other servers

`upstream.py` wraps one MCP client session per call. A job makes tens of calls over minutes, and a
fresh session each time means a restarted upstream costs one failed call, not every call after it.
Every failure, including transport failures and refused calls, is folded into the same envelope
shape, so the pipeline branches on one thing: `status` and `error.retryable`.

- **Deadlines.** Each deterministic tool has a deadline: 30 s for `probe_video`, 300 s for
  `sample_frames` and `extract_audio`, 120 s for `detect_objects`. `caption_image` and
  `transcribe_audio` are sent none: media-processing computes each call's deadline from the chosen
  model's measured speed, at most 3600 s, and would refuse a fixed one too short for a slow model
  with `DEADLINE_TOO_SHORT` before doing any work. The MCP call waits the deadline, or that 3600 s,
  plus 30 seconds (`CURATION_UPSTREAM_CALL_MARGIN_S`), so the upstream deadline, which reports a
  structured error, always fires first. A call to `index_chunk` has its own timeout (300 s by default).
- **Retries.** A media-processing call that fails with `retryable: true` is tried up to 3 times, with
  a growing pause. Each attempt uses a new idempotency key, because upstream replays a recorded failure
  under an unchanged one. `probe_video` and `index_chunk` take no idempotency key, so they are retried
  only when the server could not be reached.
- **Idempotency keys.** Keys derive from the job, the unit, the stage and the attempt, in the form
  `cur:<job>:<unit>:<stage>:a<attempt>`. A resumed unit reuses its keys, and a key stays inside
  media-processing's 256-character limit.

### Failure handling at a glance

| Situation | Result |
|---|---|
| A retryable upstream failure | Retried under a new key, up to 3 attempts |
| A permanent upstream failure on one stage | Recorded as an error; the job continues |
| A caption or detection call fails | The affected moments reach search as `upstream_failed` |
| media-processing offers no `detect_objects` (no detection model installed) | The job runs without the detect step and the region captions, and records a warning; `start_curation` returns the same warning. A plan that cannot run without detection is refused, or fails with `fatal_error` code `DETECTION_UNAVAILABLE` |
| An `index_chunk` call fails | Its bundles count as failed; later batches still run |
| `index_chunk` refuses the plan's `embedding_model` as not the tenant's | The job fails at once with `fatal_error` code `EMBEDDING_MODEL_MISMATCH`, since every later call would be refused the same way |
| One bundle over 128 KiB | That bundle fails alone |
| The source cannot be probed, is over 15 minutes, or has no video | The job fails with a `fatal_error` |
| The video ends before its container says | Handled as described above; the job is not marked partial |
| A stored plan the current limits refuse | The job fails once with `fatal_error` code `INVALID_PLAN`; it is not claimed again |
| The server stops mid-job | Lease lapses; the job resumes from its last completed unit |

### Call log

Set `CURATION_CALL_LOG=1` to write one JSON line to stderr for each attempt at an upstream call. The lines
go through the `curation.calls` logger, which has its own handler and does not propagate, so no other
logger's output changes and the root logging configuration is untouched. With the option off, nothing is
written.

| Field | Meaning |
|---|---|
| `event` | Always `upstream_call` |
| `job`, `unit`, `stage` | Where the call belongs. `stage` is `probe`, `sample`, `detect`, `caption`, `extract`, `transcribe` or `index`. The pipeline sets them in a context variable, so overlapping tasks keep their own |
| `tool`, `attempt` | The tool called, and the attempt number starting at 0 |
| `t_start`, `t_end` | `time.monotonic_ns()` when the call was sent and when it ended; comparable between containers on one host |
| `status` | `ok`, `error`, or `cancelled` for an attempt cancelled in flight, which may still have reached upstream |
| `error_code`, `retryable` | The upstream error, or `null` when the attempt succeeded |
| `elapsed_ns` | The result's `metrics.elapsed_ns`, or `null` |
| `args_n` | Lengths of the call's list-valued arguments |
| `result_n` | Lengths of the result's list-valued fields, `indexed`, and the result's `*_count` integers, such as `succeeded_count` and `failed_count` of `caption_image`, which tell a partial caption call apart |
| `queued_ns` | How long the attempt waited for a curation-side slot before `t_start`; 0 when nothing held it back |

`tests/fixtures/calllog_sample.jsonl` is a sample that the tests check. Regenerate it with
`UPDATE_CALLLOG_FIXTURE=1`.

## Bounds restated from both servers

The runtime does not import media-processing or search. `limits.py` restates the bounds it needs: for
example the 128-frame sampling ceiling, the image limits per detect and caption call, the 15 minute
source limit, and search's 30 bundles per call and 128 KiB per bundle. `tests/contract/test_upstream_limits.py`
holds every value to the constant it mirrors, so a change on either server fails that test instead of
a job. Change a bound there, and `limits.py` changes with it, in the same change.

## Deployment

- **Image.** One image, built from `deploy/Dockerfile` on `python:3.12-slim`, running as a non-root
  user, with dependencies installed from the hashed export of `uv.lock`.
- **Compose.** The `mcp-servers` stack runs it as `media-curation`, published on
  `127.0.0.1:${MEDIA_CURATION_PORT:-8766}`. It starts after PostgreSQL, search and media-processing
  are healthy.
- **Health.** `GET /health` runs `SELECT 1` against the job database. It does not check media-processing
  or search, so a healthy server can still have jobs that fail on an unreachable upstream. A failure is reported
  as `database unreachable`; the driver's text goes to the log.
- **Errors.** A failure a tool did not refuse on purpose, such as a store error, reaches the caller as
  `Error calling tool '<name>'` only (`mask_error_details`) and is logged with its traceback. An
  invalid argument is reported as its field and reason, without the value.
- **Transport.** MCP over Streamable HTTP in stateless mode, one JSON body per call.
- **Tenant.** `CURATION_DEFAULT_TENANT` must equal search's `DEFAULT_TENANT`, or moments a job indexed
  are not found by a search that names no tenant. The Compose file sets it from
  `MEDIA_MCP_TENANT_ID`, media-processing's tenant, while search reads its own `DEFAULT_TENANT`, so
  keep the two equal in `.env`.
- **Authentication.** None, by design. Deploy the server behind a gateway that authenticates callers.
  `tenant` and `classification` are caller-supplied filters, not authorization.

## Design boundaries

- **No content storage.** Derived captions, detections and transcripts live only in the search index.
- **No direct database access to search.** Indexing goes only through `index_chunk`.
- **No derivation of its own.** Every frame, caption, detection and transcript comes from
  media-processing.

## Known limitations

- **Video sources only.** media-processing's `extract_audio` needs a video track, and no tool accepts
  standalone audio, so an audio-only source fails at the probe.
- **No event moments.** The pipeline does not call `detect_video_events`. A default media-processing
  server does not offer that tool: it appears only when an analysis profile is installed, and the
  stack installs none. Search's `index_chunk` already accepts event bundles, so curating events waits
  on a profile being deployed, not on a change to search.
- **No job retention.** Job rows are kept and never deleted.
- **Cancellation between units.** A cancel takes effect before the next unit, so the window or audio
  piece in progress finishes first.
- **Sources up to 15 minutes.** This is media-processing's limit, and a longer source fails the job.

## How the design is held in place

| Suite | What it pins |
|---|---|
| `tests/unit` | The plan model, bundle building, retry and key behavior, and the pipeline against a fake media server, including every end-of-video case |
| `tests/contract` | The tool surface, and the restated bounds against both servers |
| `tests/integration` | The job store, schema baseline, worker, lease loss and resume, cancellation, and the tools, against a disposable `pgvector/pgvector:1.0.0-pg16` container |
| `tests/fuzz` | Coverage-guided Atheris harnesses for plan limits and tool arguments (replaying committed seeds in ordinary runs) |

`tests/fakes.py` validates every request with media-processing's own request models, answers with
its own result models, and runs every bundle through search's own `prepare_bundle` and
`fuse_prepared`. Both servers' sources are on the test path only.
