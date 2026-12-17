---
read this when: you are setting this server up for the first time, or a tool you expected is absent from the tool list and you need to know what to configure
owns: the local setup procedure, how to launch the server over either transport with the tool set you need, the configuration variables, and first-run troubleshooting
defers to: docs/using/first-tool-call.md for one call's full request and result envelope, docs/using/tool-api.md for what each tool takes and returns, docs/using/contract-semantics.md for identifiers, idempotency, and published artifact modes, docs/using/error-codes.md for what a failure code means, docs/using/transport.md for transport behavior, docs/using/model-profiles.md for the model supply chain behind `make prepare-models`
evidence: every `make` target below is defined in the Makefile, which a documentation check verifies; the container and interpreter commands are outside that gate
---
# Try It Locally

This page takes you from a fresh checkout to a running server a client can drive, and ends with a chain
of calls that proves it. You need Linux, Python 3.12, Docker, and `make`. The
[Glossary](glossary.md) defines the terms used below, and
[Tool Contract Semantics](contract-semantics.md) carries the rules every call obeys.

## Install Once

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --require-hashes --only-binary=:all: --no-deps \
   --requirement .github/bootstrap/requirements-uv.txt
.venv/bin/uv sync --locked --all-groups --inexact
make check-fast
```

`check-fast` proves the contracts, handlers, and decisions on the host. It decodes no media, because the
host has no media stack. That is what the image is for. The `Makefile` is the authoritative list of
every command named here.

## Build the Image and Prepare Models

The `ultralytics` bundle holds the Ultralytics YOLO models that `detect_objects` and `track_objects` use.
They are AGPL-3.0, so the default bundle leaves them out; the container suites need them.

```bash
make image
make prepare-models MODELS=default,ultralytics   # the models the container suites need
make test-integration
```

**Run the server from the image, never from the host.** Every media tool needs GStreamer and DL
Streamer from the pinned base, so a checkout alone gives you a package that imports and cannot decode a
frame. `test-integration` proves the real media path inside the image, and verifies the cache and every
committed acquisition recipe on the host first, so a missing model fails before a container starts.

**`prepare-models` is the only step that reaches the network.** It reaches it two ways. An exported
profile is produced by DL Streamer's own scripts inside the pinned image. A `direct` profile, and the
inputs of a `fetch_then_derive` profile, are fetched by the host process itself, from committed URLs on
the allowlisted origins and nowhere else, so the host needs that access as well as the Docker daemon.
Four things before the first run:

- **It installs a bundle.** With no argument, the default one, which covers every profile the real-media
  suites resolve. [Model Profiles and Acquisition](model-profiles.md) has the selection language and
  everything else about the model path.
- **You set no container user.** The `--user` that makes the export write files you own is the opposite
  under rootless and rootful Docker, so the target asks the daemon and derives it. Set
  `RUN_AS=<uid>:<gid>` only where detection cannot read the environment, such as a remote daemon or
  Docker-in-Docker. A daemon it cannot read is refused by name, never guessed. The value inverts because
  a rootless daemon already maps the container's root to your account, while a rootful one does not.
- **Proxies are forwarded, nothing else is.** `http_proxy`, `https_proxy` and `no_proxy`, in both letter
  cases.
- **It proposes rather than installs.** Nothing is installed until a human has reviewed and committed
  what an export produced, so a successful run means your cache holds the bytes this repository
  describes. [What to do when it proposes](model-profiles.md#when-it-proposes-instead-of-installing) is
  the one page you need on a first run that does not install.

## What You Configure Decides Which Tools Exist

**A tool appears only when you configured what it needs.** Leave a dependency out and the tool is
missing from `tools/list` entirely: not broken, not erroring, absent. Some variables must be set as a
pair, and setting one half stops the server from starting rather than failing on a first call. So "which
tools do I get" is a configuration question, answered before the server accepts a single request:

| Tools | Registered when | One-time preparation |
|---|---|---|
| every media tool that needs no model | a workspace root is configured | none |
| `detect_objects`, locally over published frames | `MEDIA_MCP_MODEL_CACHE_ROOT` names a cache holding an installed object-detection profile, or `MEDIA_MCP_OPERATOR_PROFILE_ROOT` holds an operator detection profile | `make prepare-models MODELS=ultralytics`, or `make describe-model` for a model of your own, see [Operator Models](model-profiles.md#operator-models) |
| `detect_video_events` | an analysis profile package is installed through its own entry point | a profile package, which you write or copy — [Installing an Analysis Profile](analysis-profiles.md) |
| `caption_image` | `MEDIA_MCP_INFERENCE_BASE_URL` and `MEDIA_MCP_INFERENCE_VISION_MODEL`, which the server requires together | an endpoint another team operates |
| `transcribe_audio` | those two, plus `MEDIA_MCP_INFERENCE_TRANSCRIBE_MODEL` | the same endpoint, serving speech as well |

Neither of the next two is a misconfiguration to fix:

- **Model bytes are never in the image**, though the profile documents that describe them are. The
  bytes live in an ignored, checksum-verified cache you mount read-only, the `.models:/models:ro`
  line in the block below. Drop **both** that mount and `MEDIA_MCP_MODEL_CACHE_ROOT` and
  `detect_objects` is simply absent from `tools/list`; drop only the mount and the server refuses to
  start, because a cache root that names nothing is an operator error rather than a served capability.
- **An analysis profile carries its own entry point.** Production code never imports a profile package,
  so `python -m media_mcp` cannot install one, and a deployment supplies the package it wants. **You
  launch that package, not this one**: it composes the server itself, so it decides which transport it
  serves, and it verifies its own assets and reads its own configuration beside the variables below.
  Whatever the package, mount its directory too, because the image excludes profile packages
  deliberately. A profile is code rather than configuration, so there is something to write — start from
  the worked package that ships here, which needs no model beyond `make prepare-models MODELS=default,ultralytics`:

  ```bash
  make serve-example-http WORKSPACE=/path/to/workspace    # http://127.0.0.1:8767/mcp
  ```

  [Installing an Analysis Profile](analysis-profiles.md) is what that package is and how to write your
  own.

**The hosted endpoint is the one row you supply from outside.** The URL, the model names, and any
credential belong to the deployment rather than to this repository, so they arrive from the environment of
whatever launches the server. Export them in that shell, and read the credential rather than typing it, so
it reaches no file and no shell history:

```bash
export MEDIA_MCP_INFERENCE_BASE_URL=https://gateway.example/v1
export MEDIA_MCP_INFERENCE_VISION_MODEL=<the gateway's vision model>
export MEDIA_MCP_INFERENCE_TRANSCRIBE_MODEL=<its speech model, and only then transcribe_audio>
read -rs MEDIA_MCP_INFERENCE_API_KEY && export MEDIA_MCP_INFERENCE_API_KEY
make probe-inference
```

**Run that last line before you start a server.** Nothing offline can check a model name — configuration
validation reaches no network, so a name the gateway does not serve registers the tool and then fails
every call, which reads like our request being wrong rather than like a name to correct.

Call `server/discover` against a running server to see exactly which tools this deployment registered.

## Connecting an Interactive Client

A client launches the server as a command and talks to it over stdio. Mount the videos below the
workspace's `inputs/`, and keep the workspace root writable, because that is where artifacts land and
how you open them afterwards:

```json
{
  "command": "docker",
  "args": [
    "run", "-i", "--rm",
    "--user", "0:0",
    "--volume", "/path/to/workspace:/workspace:rw",
    "--volume", "/path/to/repository/.models:/models:ro",
    "--tmpfs", "/tmp:rw,size=512m",
    "--env", "MEDIA_MCP_WORKSPACE_ROOT=/workspace",
    "--env", "MEDIA_MCP_SOURCE_STAGING_ROOT=/tmp",
    "--env", "MEDIA_MCP_MODEL_CACHE_ROOT=/models",
    "media-processing-mcp-server:test",
    "python", "-m", "media_mcp"
  ]
}
```

Four lines there are decisions rather than boilerplate:

- **`-i`** keeps stdin open, which is the whole transport.
- **`--user 0:0`** is the rootless-Docker value, where container 0 maps to the invoking account so
  artifacts land owned by you. This is the one place you pass it by hand, because the `make` targets ask
  the daemon instead. Run `.venv/bin/python -m acquisition.identity` to print the value this host needs.
- The **`.models`** mount serves the locally modelled tools whose profiles the cache holds:
  `detect_objects` for a detection profile, `run_frame_ocr` for a text recognition profile, and
  `track_objects` for a pose and a re-identification profile together. Drop it along with its variable
  if you want none of them. No path inside the image appears here any more: the profile documents travel with the
  package, so the cache root is the only model path you name.
- **`python -m media_mcp`** registers no analysis profile, so `detect_video_events` is absent from this
  baseline. Adding one is two changes together, never either alone: mount the profile package and
  replace this entry point with the package's own — [Installing an Analysis
  Profile](analysis-profiles.md) shows both, with a package you can run today.

To pass a credential without writing it into a file, name the variable alone rather than assigning it:
`"--env", "MEDIA_MCP_INFERENCE_API_KEY"`.

## Serving Streamable HTTP

```bash
make serve-http WORKSPACE=/path/to/workspace
```

That serves the media tools at `http://127.0.0.1:8765/mcp` from the same image, publishes the port on
loopback, and announces the bound address, the host names it answers, and the workspace identifier on
stderr. It chooses its container user the same way `prepare-models` does, from the same daemon query, so
neither mode needs an argument and `RUN_AS` overrides both.

**That choice decides who owns published artifacts, not who can read them.** The store publishes `0644`
files inside `0755` directories, from `artifacts/` downward and never on the workspace root or the mount
point, so another container reads a published frame at any UID of its own. Keep those two traversable and
that is all it takes. Whether a consuming service mounts the workspace at all, rather than being handed
bytes some other way, is not settled.

**`serve-http` mounts the model cache for you** and sets `MEDIA_MCP_MODEL_CACHE_ROOT`, so the
locally-modelled tools are present without further arguments. To build the equivalent by hand, take the
`docker run` above, replace `-i` with the first line below, add the other two, and keep everything else:

```json
    "--publish", "127.0.0.1:8765:8765",
    "--env", "MEDIA_MCP_TRANSPORT=http",
    "--env", "MEDIA_MCP_HTTP_HOST=0.0.0.0",
```

**The hosted-model tools come from your own shell.** A container sees only what it is given, so
`serve-http` forwards every `MEDIA_MCP_INFERENCE_*` variable that the shell running it has set — by name
rather than by value, which keeps the credential out of the command line and out of `docker inspect`.
Export them as above and `caption_image` and `transcribe_audio` are served here too; export none and the
server starts without them rather than failing, because a variable you did not set is not forwarded as an
empty one. The example target shares the same container shape and behaves identically.

**Your proxy travels with them, and without it a configured endpoint is unreachable.** `http_proxy`,
`https_proxy` and `no_proxy` are forwarded the same way, in both spellings, because a container starts
with none of them: measured on 2026-09-04, a served root answered `EXTERNAL_UNAVAILABLE` for every
`transcribe_audio` call while the identical request from the host succeeded — the tool was registered,
the request was well formed, and the endpoint was simply not dialable from inside. That is the hardest
kind of absence to read, so if a hosted tool reports an unreachable endpoint, check whether the shell
that ran the serve target had a proxy set for that host and whether `no_proxy` excludes it.

**The allowed-host list is the failure to know about.** Reaching the server by any name beyond the
loopback defaults means adding that `host:port` to `MEDIA_MCP_HTTP_ALLOWED_HOSTS`, and until it is there
the call is answered `421`. [Transport](transport.md#streamable-http) owns the matching rule, the
defaults, and the origin check. There is **no authentication**, so do not expose the endpoint on a
routable address.

## Configuration

Most of this is validated before the server serves anything, so an operator's mistake is a startup
failure rather than a tool call that looks like the caller's fault:

```text
media-mcp: MEDIA_MCP_WORKSPACE_ROOT must name an existing directory
media-mcp: MEDIA_MCP_WORKSPACE_ROOT is not writable by uid 1000: /workspace
media-mcp: MEDIA_MCP_MODEL_CACHE_ROOT is not a directory: /no/such/cache
media-mcp: MEDIA_MCP_INFERENCE_VISION_MODEL must be configured alongside MEDIA_MCP_INFERENCE_BASE_URL
```

Each of those exits `2` and prints on stderr, because stdout carries the protocol. Tool arguments never
carry any of these values.

| Variable | Meaning |
|---|---|
| `MEDIA_MCP_WORKSPACE_ROOT` | required; the workspace this server serves. It reads sources from `inputs/` beneath it and writes artifacts beneath it. **Checked for writability at startup**, naming the uid, because every artifact-producing tool needs it and the alternative was `ARTIFACT_WRITE_FAILED` on a later call. So are the folders already at the top of its `artifacts/` store, because a folder Docker created for another container's bind mount belongs to the daemon's user (root, on a rootful daemon) and fails every write |
| `MEDIA_MCP_SOURCE_STAGING_ROOT` | where verified source snapshots are staged; keep it private and writable. **Not validated at startup**, so a bad value first surfaces as `SOURCE_UNAVAILABLE` on a call. Defaults to the system temp directory |
| `MEDIA_MCP_PRINCIPAL_ID`, `MEDIA_MCP_TENANT_ID` | the fixed development identity, never a tool argument |
| `MEDIA_MCP_MAX_SOURCE_BYTES` | optional; overrides the source resolver's own ceiling |
| `MEDIA_MCP_MEDIA_CAPACITY` | optional; how many media pipelines this server runs at once, `1` by default. A positive integer, checked at startup. [Contract Semantics](contract-semantics.md#concurrency-and-what-a-second-call-meets) owns the rule |
| `MEDIA_MCP_CAPTION_CONCURRENCY` | optional; how many images of one `caption_image` call are sent to the vision endpoint at once, `1` by default. Results keep the submitted order. Raise it when the endpoint serves several requests at once: the IMF Florence-2 server runs one worker process per 4 of its CPUs, and the IMF compose file sets `32`, which keeps each of its workers (at most 15) busy with the next image already waiting. media-curation's default of 64 images per call assumes such a value. A model that cannot take the default gets its own: `32,qwen3-vl-30b-a3b-instruct=2` sets 32 for every vision model and 2 for that one, which must be a configured vision model's name; a count below 1, an unknown name, an empty entry, or a name or the bare count given twice stops startup |
| `MEDIA_MCP_IDEMPOTENCY_RETENTION_SECONDS`, `MEDIA_MCP_IDEMPOTENCY_MAX_RECORDS` | optional; how long a terminal result replays after its last use, `86400` (24 hours) by default, and how many terminal results are kept, `4096` by default. Both positive and checked at startup. [Contract Semantics](contract-semantics.md#identifiers-and-idempotency) owns what a caller is promised |
| `MEDIA_MCP_MODEL_CACHE_ROOT` | optional; the verified cache holding profile bytes. Which committed profiles exist is not configurable: the documents ship in the package. Absent bytes mean the profile is not installed. Some of a profile's files without the rest, or bytes at the wrong size, stop startup, naming the profile |
| `MEDIA_MCP_OPERATOR_PROFILE_ROOT` | optional; a directory of operator profile documents that `make describe-model` wrote for models you put in the cache. Requires `MEDIA_MCP_MODEL_CACHE_ROOT`, and may not equal, contain or sit inside the cache, the workspace, or the package's profile directory. Each document is checked and read once at startup; a refused document, or one whose bytes are absent or at the wrong size, stops startup naming this variable, the document and the paths. Unset changes nothing. [Operator Models](model-profiles.md#operator-models) owns the rules |
| `MEDIA_MCP_INFERENCE_THREADS` | optional; CPU inference threads per model role, as `role:count` pairs separated by commas, for example `pose_estimation:32,person_reidentification:32,object_detection:16`. The roles are `object_detection`, `text_detection`, `text_recognition`, `pose_estimation` and `person_reidentification`; an unknown role, a repeated one, or a count that is not a positive integer stops startup, naming this variable. A named role's inference element gets `ie-config=INFERENCE_NUM_THREADS=<count>,ENABLE_CPU_PINNING=NO`; pinning is always off with a count and has no setting of its own. Unset, or a role left out, keeps the plugin's own default and adds no engine configuration. `detect_objects` applies `object_detection`. `detect_video_events` applies it too; its analyzer is built by the profile package's entry point, and the entry point here, `python -m examples.cooccurrence`, passes the setting on. `track_objects` applies `pose_estimation` and `person_reidentification`, and `run_frame_ocr` applies `text_recognition`. Pin the server process's CPUs with `taskset` in the container command; the image has no `numactl` |
| `MEDIA_MCP_TRACKING_FEATURE_INTERVAL` | optional; how often `track_objects` measures torso colour and re-detects the corners its camera-motion estimate follows: on every `n`-th analysed frame, where `n` is `1`, `2` or `3`, and `3` by default. Anything else stops startup, naming this variable, because nothing past 3 was measured. Camera motion itself is estimated on every analysed frame. **The value can change results, slightly**: the tracker ignores colour, but re-detecting corners less often moves the camera-motion estimate — at most 0.98 px at a frame corner on a measured Bristol pan — and the tracker uses that estimate, so between `1` and `3` 11 of 71,796 tracker links changed over the Bristol dev windows. Each tracklet's colour averages over fewer samples at a higher value. The value is recorded in every result's `execution.configuration`, so compare tracks only between results that agree on it |
| `MEDIA_MCP_EXAMPLE_LABELS`, `MEDIA_MCP_EXAMPLE_DETECTION_PROFILE` | read by the worked profile package's own entry point, never by `python -m media_mcp`: the two object classes it looks for, `person,bicycle` by default, and the detection profile it runs on as `<id>@<version>`, `coco-detection-v1@1` by default. Any other detector, an operator's included, makes its analysis identifier `example-cooccurrence+<id>@<version>`. **A profile package brings its own variables** and this is one page's example of that — yours are yours to name and document, and a package that admits assets of its own usually adds a cache root defaulting to `MEDIA_MCP_MODEL_CACHE_ROOT`. [Installing an Analysis Profile](analysis-profiles.md) covers the pattern |
| `MEDIA_MCP_INFERENCE_BASE_URL`, `MEDIA_MCP_INFERENCE_VISION_MODEL` | both or neither, and the URL must be `http://` or `https://`; the hosted endpoint and its vision model |
| `MEDIA_MCP_INFERENCE_TRANSCRIBE_MODEL`, `_TRANSCRIBE_PROFILE`, `_TIMEOUT_SECONDS` | optional beside those two: the speech model, its capability alias (offered to callers as the model's name, so lowercase letters, digits, `.`, `_` or `-`, at most 64), and an optional cap on one request to the endpoint. A request that reaches that cap with time left fails only its own image, not the whole caption batch. Unset, a request is bounded only by its call's deadline, which is computed (the next row) |
| `MEDIA_MCP_DEADLINE_FACTOR`, `_SLACK_SECONDS`, `_FLOOR_SECONDS`, `_CEILING_SECONDS` | optional; how `caption_image` and `transcribe_audio` turn a model's measured speed into a call's deadline: `factor` times the predicted time plus `slack`, at least `floor` and at most `ceiling`. The defaults are 3, 10, 30 and 3600 seconds and mean the same on any machine, because the predicted time is measured on this one: from the last 64 calls per model, at the slow end of what they took, with a call that ran out of time counted as needing more. Measurements are kept in `.media-mcp/inference-speed.json` under the workspace, so a restart keeps them; with none yet, a call gets the ceiling. A call predicted not to fit its `timeout_seconds` or the ceiling is refused with `DEADLINE_TOO_SHORT` before anything is sent. The ceiling may not exceed 3600, and a factor below 1, a negative slack or a floor above the ceiling stops startup. The `media://inference/profiles` resource shows each model's measured speed |
| `MEDIA_MCP_INFERENCE_WARMUP` | optional, `0` by default and `1` from `installation.sh`; when `1`, the server measures each hosted model that has no measurement yet once at startup, in the background: one batch of synthetic noise images per vision model, as many as it takes at once, and ten seconds of synthetic noise per speech model. A first real call then gets a deadline fitted to this machine instead of the ceiling, and the model is warm. Vision and speech are measured side by side. A model that is not up yet (the endpoint reports itself unavailable or rate-limited, as it does while a model downloads or loads) is asked again with a growing pause, at most a minute, for up to 12 hours; any other refusal is reported on stderr and the model skipped. Nothing leaves the process but those synthetic inputs, and startup never waits or fails for it. Anything but `1`/`0` (or `true`/`false`, `yes`/`no`) stops startup |
| `MEDIA_MCP_INFERENCE_VISION_PROFILES`, `MEDIA_MCP_INFERENCE_TRANSCRIBE_PROFILES` | optional; the models a caller may choose per call with `options.model_profile`, as `name=model` pairs separated by commas, for example `florence2-base=microsoft/Florence-2-base,qwen3-vl-30b-a3b-instruct=Qwen/Qwen3-VL-30B-A3B-Instruct`. The first is the default. Every name is yours to give: lowercase letters, digits, `.`, `_` or `-`, at most 64, each once, and it appears in tool descriptions and in every result's `execution.model_profile`. A vision list stands in for `MEDIA_MCP_INFERENCE_VISION_MODEL`; when both are set the single model must be the list's first, and a speech list leaves `_TRANSCRIBE_PROFILE` empty. Anything else stops startup, naming the variable. Without a list a deployment offers its one model as `image-captioning` or `speech-to-text`, exactly as before. The `media://inference/profiles` resource lists what is offered, for a UI. `installation.sh` writes both lists from the models you pick. **How a vision model is prompted follows from its identifier**: one containing `florence` is sent Florence-2's task tokens (`frame-caption-v2` sends `<MORE_DETAILED_CAPTION>`), and every other is sent `frame-caption-v2`'s written instruction with `temperature` 0 and a length cap, so both give one dense paragraph |
| `MEDIA_MCP_INFERENCE_API_KEY` | optional; the `Bearer` credential, omitted from the request entirely when unset. It lives in the environment and is **never written to any file** |
| `MEDIA_MCP_TRANSPORT` | `stdio` by default, or `http` for Streamable HTTP at `/mcp` |
| `MEDIA_MCP_HTTP_HOST`, `MEDIA_MCP_HTTP_PORT` | where HTTP binds; `127.0.0.1` and `8765` by default. A container binds `0.0.0.0` and publishes the port on loopback |
| `MEDIA_MCP_HTTP_ALLOWED_HOSTS`, `MEDIA_MCP_HTTP_ALLOWED_ORIGINS` | every `host:port` a client may dial, and the browser origins to accept. Both are exact matches, and origins are empty by default. The host default is the two loopback names **and this machine's own hostname**, all at the configured port, so a container whose hostname is the name callers dial needs no list of its own |

## Prove It End to End

Put a source in the workspace first. Any MP4 works; this uses a committed fixture so the values below
are reproducible:

```bash
mkdir -p /path/to/workspace/inputs
cp tests/media/h264-omz-crossroad-1f.mp4 /path/to/workspace/inputs/
```

**Then call `list_workspace_inputs` first, whichever transport you use.** It takes no arguments, returns
up to 32 sources with the `expected_sha256` a media call requires, and says `truncated` when the
workspace held more. Nothing else can give you that digest.

Four calls, each feeding the next. This is the shape of every chain a caller writes: **ask what is
there, ask what it is, produce something, then work on what you produced.**

```text
(1) list_workspace_inputs  {}
  -> uri  "workspace://inputs/h264-omz-crossroad-1f.mp4"
     expected_sha256  "2ec3aeef49b18ba4..."

(2) probe_video  source: (1)'s uri and checksum
  -> duration_ns 1000000000, 1280x434, has_audio false
     frame_rate_numerator null

(3) sample_frames  source: the same two values
      options: source_range 0 to 1000000000,
               interval_ns 40000000, max_frames 1
      idempotency_key: any string of yours
  -> artifacts[0].uri  "workspace://artifacts/frames/4f028ff4....jpg"
     artifacts[0].sha256  "sha256:..." for the bytes just published

(4) detect_objects  images: [{ artifact_uri:    (3)'s uri,
                               expected_sha256: (3)'s sha256 }]
      options: detection_profile_id "coco-detection-v1",
               detection_profile_version 1, min_confidence 0.5
  -> 4 detections, every one labelled "car"
     execution.reproducibility "model_bound"
```

Step (4) uses the `ultralytics` bundle's detector, so it needs `make prepare-models MODELS=ultralytics`. It
answers `car` on this frame because it knows eighty COCO classes. **Its labels are DL Streamer's
spelling of COCO rather than the canonical one**, so match on
[the profile's own label set](tool-api.md#detect_objects) rather than on a COCO list you brought. A
profile identifier or version that is not installed is refused with `ANALYSIS_PROFILE_UNSUPPORTED`
before any media work.

### Five Rules the Chain Shows

- **An artifact's checksum carries a `sha256:` prefix and a source's does not**, so the two are not
  interchangeable when you paste one into the next call.
- **An unreported value comes back null, never zero.** That fixture reports no frame rate, so step (2)
  answers `null` rather than `0`
  ([time semantics](contract-semantics.md#time-semantics)).
- **Step (3) decodes its whole range** whether it returns one image or a hundred, so the range is what
  costs time. Keep it tight.
- **`reproducibility` tells you whether to cache the answer.** Steps (2) and (3) are `deterministic`.
  Step (4) is `model_bound`, meaning a model produced it and the same call can answer differently later.
- **`idempotency_key` makes a retry safe.** Reuse it with the same arguments and the recorded result
  replays instead of the work running twice; reuse it with different arguments and the call is refused
  ([identifiers and idempotency](contract-semantics.md#identifiers-and-idempotency)).

Artifacts land under your workspace mount, published readable so any local process can open one
([published modes](contract-semantics.md#sources-and-artifacts)). Step (4) is also
the pattern the hosted-model tools follow: `caption_image` takes published frames or crops, and
`transcribe_audio` takes the WAV `extract_audio` published, so what you produce is what you then
describe. [Your First Tool Call](first-tool-call.md) shows one exchange's full request and result
envelope, and [Tool API Reference](tool-api.md) covers what each tool takes and returns.

## When a First Call Fails

| Symptom | Cause |
|---|---|
| the tool you wanted is absent from `tools/list` | you did not configure its dependency. See the table above |
| `list_workspace_inputs` returns an empty list | nothing admissible sits directly below the workspace's `inputs/` |
| HTTP `421` | the `Host` you dialed is not in the allowed list. `/health` applies the same rule, so it answers `421` too |
| `SOURCE_CHECKSUM_MISMATCH` | a computed or edited digest; copy it from `list_workspace_inputs` |
| `SOURCE_UNAVAILABLE` on every call | often `MEDIA_MCP_SOURCE_STAGING_ROOT` naming a directory the server cannot write |
| `ARTIFACT_WRITE_FAILED` | the container user cannot write your workspace: under rootless Docker, see `--user 0:0` above. When the message says the artifact folder is not writable by the server's uid, a folder in the workspace belongs to another user (often one Docker created for a bind mount): `sudo chown -R` it to the user the server runs as. The server logs the folder and the errno |
| `DEADLINE_EXCEEDED` or `EXTERNAL_UNAVAILABLE` on a hosted-model call | the container cannot reach the endpoint. It inherits none of your shell's proxy settings, so pass `http_proxy`, `https_proxy`, and `no_proxy` in; which code you get depends on how the connection fails |
| `EXTERNAL_UNAVAILABLE` from a reachable gateway | the gateway answered but the model behind it did not. The [Failure Code Registry](error-codes.md#the-inference-endpoints-own-failures) records this as routine |
| `CAPACITY_EXCEEDED` | every media slot is busy, one by default (`MEDIA_MCP_MEDIA_CAPACITY` above). The refusal leaves your idempotency key free to retry |
| a validation error naming a field you sent | unknown fields are refused rather than ignored, so read the advertised schema instead of guessing |

## Where to Look Next

Read [Your First Tool Call](first-tool-call.md) to see what one of these tools actually returns,
[Tool API Reference](tool-api.md) for every tool's arguments and result, and
[Transport](transport.md) for what the wire does.

| Question | Place to look |
|---|---|
| Where is the server code? | `src/media_mcp/` |
| Where are examples of calling it? | `tests/protocol/` and `tests/integration/` |
| Where are the tiny example videos? | `tests/media/` |
| Where are the schemas these tools advertise? | `contracts/media-mcp/`, at the repository root |
