# media-curation MCP server

Curates a video into the search index as one background job. The agent makes one call to start a
job and polls it by id. The job calls media-processing to sample, detect, caption and transcribe,
and calls video-curation-search's `index_chunk` to index the results. No derived result passes
through the agent model, so the agent's work stays the same whatever the video's length.

Design, recovery, deployment and the call log are in [docs/architecture.md](docs/architecture.md).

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

`frames-full` and `full` detect objects with media-processing's `coco-detection-v1`, an Ultralytics YOLO model
(AGPL-3.0) that is not installed by default. The installer adds it when you accept its license (`IMF_YOLO=1
./installation.sh`, see [Object Detection Models](../../docs/installation.md#object-detection-models-agpl-30)); outside
the installer, `make -C ../media-processing prepare-models MODELS=ultralytics`, then restart media-processing.

Without a detection model media-processing offers no `detect_objects`. A job then leaves out the steps that need it:
its frames are captioned whole (no detect step, no region captions), `frames-full` runs as `frames-captioned`, and
`full` as `frames-captioned` plus `transcript`. Each job asks media-processing for its tools when it starts, and
records a warning when it leaves a step out; `start_curation` returns the same warning at once. A plan that cannot
run without detection, such as frames with detection but no caption, is refused. If media-processing cannot be asked,
the plan runs as given: then each detection call fails, and search refuses every frame bundle that carries the
failure.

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

- A plan outside its bounds is refused: `frames.interval_ns` at least 1/30 s (30 frames a second),
  `frames.keyframe_window_ns` at least 1 s, and `range.end_ns` at most 15 minutes.
- `source_uri` must be `workspace://inputs/` followed by plain path segments: none empty, `.` or
  `..`, and no backslash or control character, the rule media-processing applies.
- `detect` and `caption` need `frames`; `caption.regions` needs `detect`; frames alone are refused
  because they carry no text to index.
- `caption.prompt_profile` is `frame-caption-v1` by default, and v1 captioned results are sufficient for the
  search function. With `frame-caption-v1`, an object's caption is requested from the whole frame plus its box, so a
  model that ignores the box can describe the whole frame. `frame-caption-v2` cuts the object out first. What this
  means in the Demo UI: [Object Captions](../../docs/demo-app-boundaries.md#object-captions).
- `caption.images_per_call` counts a frame and its regions together, and a frame never splits across
  calls. The default is media-processing's maximum of 64. A caption call that overruns its 300 s
  deadline loses every caption in it, so on a captioner with few workers lower it until a call fits
  well inside.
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

A job moves each result between media-processing and the search index in two stages:

1. **Probe.** `probe_video` verifies the source and reads its duration. A source that cannot be
   probed, has no video for a frames plan, or runs over 15 minutes fails the job with `fatal_error`.
2. **Index speech and frames in parallel.** Speech becomes searchable long before captioning ends,
   and a failure on one side does not stop the other.
   - **Speech** (plans with a transcript): `extract_audio` splits the audio into pieces,
     `transcribe_audio` transcribes each piece, and `index_chunk` indexes one bundle per segment.
   - **Frames:** `sample_frames` selects frames in windows, then, as the plan asks,
     `detect_objects` finds regions and `caption_image` captions each frame, and `index_chunk`
     indexes the results.

## Job lifecycle

`queued -> running -> succeeded | partial | failed | cancelled`

`partial` means some moments or steps failed and the rest are searchable. How the final status is
decided, and how a job resumes after a restart, are in [docs/architecture.md](docs/architecture.md).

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
| `CURATION_CALL_LOG` | `0` | Set to `1` to write one JSON line per upstream call attempt to stderr; fields in [docs/architecture.md](docs/architecture.md#call-log) |

## Run

The Compose stack in `mcp-servers/` runs it as `media-curation` on
`127.0.0.1:${MEDIA_CURATION_PORT:-8766}`, with no authentication, behind the toolkit gateway.

## Tests

Requires Python 3.12 and `uv` 0.13.4 or later. Integration tests also need Docker, because each run
starts a disposable `pgvector/pgvector:1.0.0-pg16` container.

```bash
uv sync --locked --group fuzz        # the fuzz group adds Atheris for tests/fuzz
.venv/bin/python -m pytest tests     # add -n 2 to run in parallel
```

`./check.sh --test` at the repository root runs this suite with the other servers', as CI does.
`pytest tests/fuzz --fuzz-seconds 60` fuzzes the harnesses ([../fuzzing/README.md](../fuzzing/README.md)).

Dependency ranges live in `pyproject.toml`. After changing them, regenerate `uv.lock` and the
`requirements*.txt` exports as [docs/contributing.md](../../docs/contributing.md) describes;
`tests/unit/test_dependency_lock.py` fails until you do.
