# Writing scenarios

A scenario is a plain pytest test under `tests/scenarios/<suite>/`. Put a new kind of test (API checks, upgrade
checks, cross-service integration) in a new suite directory next to `e2e/`: `scenarios/conftest.py` loads the
plugin for all of them.

## Rules

- **Ask for what you need through fixtures.** A fixture fails the test, with a fix, when its service does not
  answer its health check. Do not skip a scenario because something it needs is missing: that hides a broken
  stack. Skip only a scenario that deliberately does not apply, and say why in its reason.
- **Clean up everything you create** with `cleanup.add(label, fn)` right after creating it. Callbacks run last-in,
  first-out, even when the test fails. A callback that raises fails the run, so wrap MCP calls in `ok()`.
- **Stop a curation job before deleting its content**, in one callback: `purge_content` from `maif_tests.wait`.
  `cancel_curation_job` only flags a running job, and the unit in flight would index the video again.
- **Isolate MCP state** with the `tenant` fixture. Content in the default tenant is shared with real users.
- **Share an expensive step** (a curation job, an agent turn) through a module-scoped fixture that uses
  `module_cleanup`, and let several small tests assert on its result. Do not pass results between tests through
  globals: `-k`, `-m` or xdist would then break them.
- **Mark** expectations on model output `quality`, and anything longer than a few seconds `slow`.

## Fixtures

| Fixture | Scope | Provides |
|---|---|---|
| `stack` | session | `stack.config` (the resolved `StackConfig`) and `stack.require(name)`, which returns a health-checked `Service` |
| `mcp` | session | `.processing`, `.curation`, `.search`: `McpClient`s, each health-checked on first use |
| `langflow` | session | A logged-in `Langflow` client |
| `agent` | session | The `DemoUi` client: the path a user takes to the agent |
| `tenant` | session | `maif-test-<run id>` |
| `media` | session | `media(name)` returns a `MediaFixture` from this checkout's `mcp-servers/media-processing/tests/media/`, checked against its manifest |
| `workspace` | session | Holds the stack lock (`inputs/.maif-test.lock`); `workspace.stage(fixture, cleanup)` copies a video into the workspace and registers its removal |
| `cleanup` | function | The cleanup stack for one test |
| `module_cleanup` | module | The cleanup stack for a module-scoped fixture |

`McpClient.call` returns a `ToolCall`; `ok(call)` asserts it succeeded and returns its payload. The MCP SDK checks
every result against the tool's `outputSchema`, so a contract violation fails the call.

## Helpers

- `maif_tests.expect`: `ok`, `evidence_within`, `check_keywords`, `strip_think`
- `maif_tests.wait`: `poll_curation_job` (fails, and cancels the job, at its deadline), `stop_curation_job`
  (cancels and waits until the job ends), `purge_content` (stops jobs, deletes content, checks it is gone),
  `searchable`, and `retry_capacity` (retries only a retryable `CAPACITY_EXCEEDED`). Every deadline is scaled by
  `MAIF_TIMEOUT_SCALE`.

## Example

```python
import pytest

from maif_tests.expect import ok


@pytest.mark.smoke
def test_probe(workspace, mcp, media, cleanup) -> None:
    staged = workspace.stage(media("h264-aac-2s.mp4"), cleanup)
    probed = ok(mcp.processing.call("probe_video", {"source": {"uri": staged.uri, "expected_sha256": staged.sha256}}))
    assert probed["data"]["duration_ns"] > 0
```

## Verifying changes to the harness

`./check.sh --test` runs `tests/selftests/`. It covers the configuration, the clients, staging, the waits and the
plugin's rules (required services, cleanup), and checks that every scenario still collects. The
scenarios themselves can only be proved on an installed stack.
