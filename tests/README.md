# Media AI Framework tests (`tests/`)

pytest scenarios that check an installed Media AI Framework stack the way a user drives it: a video, a search
query or a chat message goes in, and the expected answer has to come out. The scenarios run on the host,
against the services `./installation.sh` deployed.

## Layout

| Path | What it holds |
|---|---|
| `scenarios/e2e/` | End-to-end journeys: stack health, media processing, curation and search, the agent |
| `scenarios/conftest.py` | Loads `maif_tests.plugin` for every suite under `scenarios/` (more suites go next to `e2e/`) |
| `src/maif_tests/` | The harness: configuration, clients, media staging, waits, assertion helpers, pytest plugin |
| `scenarios/bench/`, `src/maif_bench/` | The benchmarks and their measuring library: [docs/benchmarks.md](docs/benchmarks.md) |
| `selftests/` | Offline tests of the harness itself, run by `./check.sh --test`; they need no stack |

## Running

After `./check.sh --install-only`, the locked environment is `.tools/envs/tests`. From the repository root:

```bash
.tools/envs/tests/bin/pytest tests/scenarios/e2e                  # every scenario
.tools/envs/tests/bin/pytest tests/scenarios/e2e -m smoke         # health, MCP contracts, probe_video
.tools/envs/tests/bin/pytest tests/scenarios/e2e -m "not agent"   # a stack without Langflow
.tools/envs/tests/bin/pytest tests/scenarios/e2e -m "not quality" # functional checks only
.tools/envs/tests/bin/pytest tests/scenarios/e2e --junitxml=e2e.xml
.tools/envs/tests/bin/pytest tests/selftests                      # the offline self-tests
```

`cd tests && uv sync --locked && uv run pytest scenarios/e2e` works too.

**A missing requirement fails, it does not skip.** A scenario whose service is down, unconfigured or misbehaving
fails, and its message names the service, the URL it tried and the fix. To run less, say so explicitly with `-m`
or `-k`.

| Marker | Scenarios |
|---|---|
| `smoke` | Service health, control-plane proxies, MCP tool contracts, Origin/Host guards, `probe_video` |
| `curation` | Curation, dedup, index state, search, evidence, classification filter, deletion |
| `agent` | A chat turn through the demo UI that asks the Langflow agent to index a video |
| `slow` | Takes more than a few seconds (model inference or curation) |
| `quality` | Expectations on model output (captions, the agent's answer) |

## Configuration

By default the scenarios read the `.env` files `./installation.sh` writes in this checkout, and fall back to the
installer's ports. Environment variables override them, so the scenarios can target any deployment:

| Variable | Default |
|---|---|
| `MAIF_MEDIA_PROCESSING_URL` | `http://127.0.0.1:$MEDIA_PROCESSING_PORT` from `mcp-servers/.env`, else port 8765 |
| `MAIF_MEDIA_CURATION_URL` | `MEDIA_CURATION_PORT`, else port 8766 |
| `MAIF_VIDEO_CURATION_SEARCH_URL` | `VIDEO_SEARCH_PORT`, else port 8000 |
| `MAIF_CONTROL_PLANE_URL` | `IMF_CP_PORT` from `ui/control-plane/.env`, else port 8080 |
| `MAIF_LANGFLOW_URL` | `LANGFLOW_URL` from `ui/demo/.env`, else port 7860 |
| `MAIF_DEMO_UI_URL` | `DEMO_PORT` from `ui/demo/.env`, else port 5173 |
| `MAIF_LANGFLOW_API_KEY` | `LANGFLOW_API_KEY` from `ui/demo/.env`, else Langflow's `auto_login` |
| `MAIF_WORKSPACE_DIR` | `MEDIA_WORKSPACE_HOST_PATH` from `mcp-servers/.env`, else `mcp-servers/media-processing/.workspace` |
| `MAIF_CHECKOUT` | This checkout: the one `./installation.sh` ran in, whose `.env` files and containers are used |
| `MAIF_TIMEOUT_SCALE` | `1`: a multiplier for every wait, for slow hosts |

The run prints the resolved URLs in its header. Videos are staged by copying them into the workspace's
`inputs/` directory, so `MAIF_WORKSPACE_DIR` must be the host path mounted at `/workspace` in media-processing.

## Isolation and cleanup

- Only one run uses a stack's workspace at a time: the `workspace` fixture holds an exclusive `flock` on
  `inputs/.maif-test.lock` (which stays in place, invisible to media-processing and the demo UI), waiting up to
  15 minutes (times `MAIF_TIMEOUT_SCALE`) if another run, another checkout, or an xdist worker is active.
- MCP-level scenarios use a tenant of their own, `maif-test-<run id>`.
- Staged inputs are named `maif-test-<run id>-<video>`. After acquiring the stack lock, each run removes any
  `maif-test-*` inputs left behind by earlier runs (crashed or `--maif-keep`) without touching other files.
- Everything a scenario creates is removed afterwards, even when it fails, and a failed removal fails the run.
  A curation job is stopped, and waited for, before its content is deleted. `--maif-keep` leaves it all in place
  for inspection (still releasing the stack lock) until the next run sweeps the inputs.
- The agent scenario has to curate into the demo's default tenant (`DEMO_TENANT`, else `local`). It fails if its
  video is already indexed there, and stops its curation job before deleting the video from that tenant.

A failing scenario's report includes the logs that this checkout's containers wrote while it ran, with secrets
from the installed `.env` files removed. This needs access to the local Docker socket (`DOCKER_HOST`, the rootless
socket, or `/var/run/docker.sock`); without it the report says why the logs are missing.

Writing a scenario: [docs/writing-scenarios.md](docs/writing-scenarios.md).
