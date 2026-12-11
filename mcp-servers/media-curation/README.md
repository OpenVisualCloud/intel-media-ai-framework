# media-curation MCP server

Curates a video into the search index as one background job. The agent makes one call to start a
job and polls it by id. The job calls media-processing to sample, detect, caption and transcribe,
and calls video-curation-search's `index_chunk` to index the results. No derived result passes
through the agent model, so the agent's work stays the same whatever the video's length.

How the server is built, how a job runs and how it recovers are in [docs/architecture.md](docs/architecture.md).

media-processing stays a set of single-purpose tools, and search still never calls
media-processing. This server is the only one that calls both, over MCP HTTP; it imports neither.

## Tools

| Tool | What it does |
|---|---|
| `start_curation(source_uri, source_sha256, classification, plan, tenant?, vision_model?, speech_model?, embedding_model?)` | Queues a job and returns its `job_id` at once. The same video, plan, classification and tenant while a job is still active returns that job (`deduplicated: true`). The three model arguments apply on top of the plan; see [Choosing models](#choosing-models). |
| `get_curation_job(job_id)` | Status, progress per stage, indexed, skipped and failed counts, the first failures, and `error_kinds`, every failure counted by stage and code. The reply size is bounded. |
| `cancel_curation_job(job_id)` | Cancels a queued job at once; a running one stops before its next unit. Moments already indexed stay; search's `delete_content` with the `job_id` removes them. |
| `list_curation_plans()` | The named presets and the steps each runs. |

At query time the agent uses search's `search` and `retrieve_evidence`, and media-processing's tools
directly for a closer look at a time range.

## Plans

`plan` is a preset name or a plan object. Unknown fields are refused.

| Preset | Steps |
|---|---|
| `frames-captioned` | 1 frame per second, each captioned |
| `frames-full` | 1 frame per second, objects detected, each frame and its 8 most confident objects captioned |
| `transcript` | Speech, transcribed in 30 s pieces |
| `full` | `frames-full` plus `transcript` |

```json
{
  "range":      { "start_ns": 0, "end_ns": null },
  "frames":     { "mode": "interval", "interval_ns": 1000000000 },
  "detect":     { "detection_profile_id": "coco-detection-v1", "detection_profile_version": 1,
                  "min_confidence": null, "images_per_call": 32 },
  "caption":    { "prompt_profile": "frame-caption-v1", "model_profile": null, "regions": true,
                  "max_regions_per_frame": 8, "images_per_call": 64 },
  "transcript": { "language": null, "model_profile": null, "piece_duration_ns": 30000000000,
                  "overlap_ns": 0 },
  "embedding_model": null
}
```

- A plan is bounded in the work it asks for: `frames.interval_ns` is at least 33,333,334 (30 frames a
  second), `frames.keyframe_window_ns` at least 1 s, and `range.end_ns` at most 15 minutes, so a
  longest source makes at most 27,000 interval frames or 900 keyframe windows. A plan outside these is
  refused; a job stored before the limits that holds one fails once with `fatal_error` code
  `INVALID_PLAN`.
- `source_uri` must be `workspace://inputs/` followed by plain path segments: none empty, `.` or
  `..`, and no backslash or control character, the rule media-processing applies.
- `detect` and `caption` need `frames`; `caption.regions` needs `detect`; frames alone are refused
  because they carry no text to index.
- `caption.images_per_call` counts a frame and its regions together, and a frame never splits across
  calls, because a frame bundle carries one caption result. The default is media-processing's
  maximum of 64, because caption calls run one after another and each call ends with a drain in
  which the captioner's workers idle. It assumes media-processing sends a call's images several at
  once (`MEDIA_MCP_CAPTION_CONCURRENCY`: 32 in the compose file). media-processing sizes each
  call's deadline from the chosen model's measured speed, and a frame it does not reach in time fails
  as `upstream_failed`, so on a slow model, or a captioner with few workers, lower it.
- `transcript.overlap_ns`, at most half of `piece_duration_ns`, keeps a word on a cut whole when
  above 0 but indexes the overlapped speech twice.

## Choosing models

| Choice | Where | What it does |
|---|---|---|
| Captioning model | `caption.model_profile`, or `vision_model` | Sent to every `caption_image` call as `options.model_profile`. |
| Speech model | `transcript.model_profile`, or `speech_model` | Sent to every `transcribe_audio` call as `options.model_profile`. |
| Embedding model | `embedding_model`, in the plan or as an argument | Sent to every `index_chunk` call as `model_id`, as a check. |

- **Captioning and speech** models are named the way media-processing's operator named them (for
  example `florence2-base` or `whisper-small`). The `caption_image` and `transcribe_audio`
  descriptions, and the `media://inference/profiles` resource, list the names a deployment offers.
  Leave a choice out to use media-processing's default, the first model installed. A name it does not
  offer fails each of those calls with `ANALYSIS_PROFILE_UNSUPPORTED`.
- **The embedding model** belongs to the tenant, not the job: it is chosen once with search's
  `select_embedding_model`. A job only checks it. If the tenant embeds with another model, search
  refuses the job's first `index_chunk` call and the job fails with `fatal_error` code
  `EMBEDDING_MODEL_MISMATCH`, having indexed nothing. Leave it out to index with whatever the
  tenant's model is.
- **The reranker** is chosen per `search` call, so a curation job has no say in it.
- An argument applies on top of a preset, so `plan: "full", vision_model: "florence2-base"` runs the
  `full` preset with that model. A captioning or speech model for a step the plan does not run is
  ignored, so one choice of models, such as a pipeline's model selector, fits every preset:
  `plan: "transcript"` with both models transcribes with the speech model and nothing else. A
  different model than the plan names is refused. The models a job uses are part of its plan, so
  they are part of its hash and the job's identity; an ignored one is not.
- `caption_image` and `transcribe_audio` are sent no deadline, because media-processing computes each
  one from the chosen model's measured speed and refuses outright one that a fixed deadline is too
  short for. A job waits up to 3600 s, the longest deadline it can compute, plus the margin.

## How a job runs

1. `probe_video` gives the verified source identity and duration. A source that cannot be probed, is
   not seekable, has no video for a frames plan, or runs over 15 minutes fails the job with
   `fatal_error`. So does a range past the source's end, an empty range, or no `range.end_ns` for a
   container that declares no duration.
2. If the plan has a transcript, one `extract_audio` call splits the audio into pieces.
3. The speech and the frames then run side by side, each one unit at a time, so the speech is
   searchable long before the captioning ends. A failed unit on one side does not stop the other.
   Speech: `transcribe_audio` per piece, then `index_chunk` with one bundle per segment.
   Frames are sampled in windows of at most 128 frames. For each window: `sample_frames`, then
   `detect_objects` in batches, then `caption_image` with each frame and its regions in one call,
   then `index_chunk` in calls of at most 30 bundles.
   Upstream fails a whole `sample_frames` call for a frame it cannot supply, so the job handles the
   two modes differently. In interval mode it means the video ends before a target, which happens
   when the container declares more time than its video track holds, for example because the audio
   runs longer. The job then finds how many targets exist by bisection, samples those, records a
   warning, and skips later windows without calling upstream. In keyframe mode it means the window
   holds no codec access point, so the window is recorded as empty with a warning. Neither marks the
   job `partial`; any other failure still does.

Audio extraction, sampling and detection share media-processing's media gate
(`MEDIA_MCP_MEDIA_CAPACITY`), while captioning and transcription each have a bound of their own, and
a full gate refuses a call. Extracting first means no two calls of one job meet at a gate.

Each bundle carries the results cut to the moment's own image, as search requires. A result that
failed upstream is passed through whole, so search records that moment as `upstream_failed` instead
of indexing it without its text.

A retryable upstream failure is retried under a new idempotency key, because upstream replays a
recorded failure under an unchanged one. Keys derive from the job, the unit and the stage, so a
resumed unit reuses its keys.

## Job lifecycle

`queued -> running -> succeeded | partial | failed | cancelled`

- `succeeded`: at least one moment indexed, and every other moment skipped as having no text.
  `partial`: some moments or steps failed and the rest are searchable. `failed`: nothing was
  indexed, even with no error, or the job could not run.
- Jobs live in the `curation` schema of the stack's PostgreSQL, created at startup by
  `sql/schema.sql`, with its checksum recorded in `curation.schema_baseline`. A differing checksum
  stops the server: drop the `curation` schema to recreate it. Search's tables are not touched.
- A job holds bookkeeping only: what was asked, units completed, counts and the first failures.
  Captions, detections and transcripts live only in the search index.
- A worker holds a renewed lease on each running job. A job whose lease lapses, for example after a
  restart, is resumed by the next claim from its last completed unit.

## Configuration

Environment variables, then `src/curation/config.yaml`, then the defaults in `config.py`.

| Variable | Default | Meaning |
|---|---|---|
| `MEDIA_MCP_URL` | `http://localhost:8765/mcp` | media-processing |
| `SEARCH_MCP_URL` | `http://localhost:8000/mcp` | video-curation-search |
| `CURATION_DEFAULT_TENANT` | `local` | Tenant for a job that names none. Compose sets it from `MEDIA_MCP_TENANT_ID`. Keep search's `DEFAULT_TENANT` equal to it, or curated moments are not found by a search that names no tenant. Moments are embedded with that tenant's embedding model in search; cancel this tenant's jobs before search's `clear_index`, or a running job indexes into the cleared tenant, and a job whose moments fail as `embedding_model_changed` had the model switched under it. |
| `PGHOST`, `PGPORT`, `PGDATABASE`, `PGUSER` | `localhost`, `5432`, `agentdb`, `agentuser` | Job database |
| `CURATION_PG_PASSWORD` | falls back to `PGPASSWORD` | Secret, environment only |
| `CURATION_PG_POOL_MIN_SIZE`, `CURATION_PG_POOL_MAX_SIZE` | `1`, `5` | Job database connection pool |
| `CURATION_PG_STATEMENT_TIMEOUT_S` | `30` | Statement timeout on the job database |
| `CURATION_MAX_CONCURRENT_JOBS` | `1` | Jobs per replica |
| `CURATION_POLL_INTERVAL_S` | `2` | How often the worker looks for queued jobs when not woken |
| `CURATION_LEASE_S` | `120` | Job lease, renewed every third of it |
| `CURATION_UPSTREAM_ATTEMPTS` | `3` | Attempts per retryable upstream failure |
| `CURATION_UPSTREAM_RETRY_BACKOFF_S` | `5` | Pause before a retry, multiplied by the attempt number |
| `CURATION_UPSTREAM_CALL_MARGIN_S` | `30` | Added to each media-processing deadline to bound the MCP call |
| `CURATION_INDEX_CALL_TIMEOUT_S` | `300` | Timeout of one `index_chunk` call |
| `CURATION_MAX_RECORDED_ERRORS` | `20` | Failures kept in full per job |
| `CURATION_CALL_LOG` | `0` | Set to `1` to write one JSON line per upstream call attempt to stderr; see [Call log](#call-log) |

`src/curation/limits.py` restates the bounds of both upstream servers; a contract test holds each to
the constant it mirrors.

## Call log

With `CURATION_CALL_LOG=1`, each attempt at an upstream call writes one JSON object to stderr through the
logger `curation.calls`. The logger has its own handler and does not propagate, so no other logger's lines
appear and the root logging configuration is untouched. Off, it writes nothing.

Fields: `event` (`upstream_call`), `job`, `unit`, `stage` (`probe`, `sample`, `detect`, `caption`,
`extract`, `transcribe`, `index`), `tool`, `attempt`, `t_start` and `t_end` (`time.monotonic_ns()`, shared by
containers on one host), `status` (`ok`, `error`, or `cancelled` for an attempt cancelled in flight, which
may still have reached upstream), `error_code`, `retryable`, `elapsed_ns` (the result's
`metrics.elapsed_ns`), `args_n` (lengths of list-valued arguments), `result_n` (lengths of list-valued
result fields, `indexed`, and the result's `*_count` integers, such as caption_image's `succeeded_count` and
`failed_count`, which tell a partial caption call apart), and `queued_ns` (how long the attempt waited for a
curation-side slot before `t_start`; 0 when nothing holds it back). The job, unit and stage come from a context
variable set by the pipeline, so overlapping tasks keep their own.
`tests/fixtures/calllog_sample.jsonl` is a sample, checked by the tests; regenerate it with
`UPDATE_CALLLOG_FIXTURE=1`.

## Run

The Compose stack in `mcp-servers/` runs it as `media-curation` on `127.0.0.1:${MEDIA_CURATION_PORT:-8766}`.
It has no authentication: like the other servers, it is fronted by the toolkit gateway.

## Tests

Python 3.12 and `uv` 0.13.4 or later.

```bash
uv sync --locked --group fuzz              # fuzz: Atheris, for tests/fuzz
.venv/bin/python -m pytest tests            # integration tests need Docker
.venv/bin/python -m pytest tests -n 2       # in parallel; each worker starts its own PostgreSQL container
```

`./check.sh --test` at the repository root runs the whole suite this way, and CI runs it on every pull
request.

- `tests/fakes.py` validates every request with media-processing's own request models, answers with
  results built by its own result models, and runs every bundle through search's own
  `prepare_bundle` and `fuse_prepared`. Both servers' sources are on the test path only.
- `tests/integration` runs the job store, the worker and the tools against a disposable
  `pgvector/pgvector:pg16` container.
- `tests/fuzz` replays the fuzz harnesses' seeds; `pytest tests/fuzz --fuzz-seconds 60` fuzzes them
  ([../fuzzing/README.md](../fuzzing/README.md)).

Dependency ranges live in `pyproject.toml`. After changing them:

```bash
uv lock
uv export --locked --no-dev --no-emit-project --format requirements.txt --output-file requirements.txt
uv export --locked --no-emit-project --format requirements.txt --output-file requirements-dev.txt
```

`tests/unit/test_dependency_lock.py` fails until they are rerun. It checks that every line of both exports is
an exact, hashed pin of what `uv.lock` records, and that the image installs only `requirements.txt`. With the
repository's pinned uv on `PATH` (`mcp-servers/media-processing/.github/bootstrap/requirements-uv.txt`), it
also checks that `uv.lock` is current and that the exports match what `uv export` writes now.
