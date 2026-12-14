# Fuzzing the MCP servers

Coverage-guided [Atheris](https://github.com/google/atheris) harnesses for the MCP servers' trust boundaries. Each
server keeps its harnesses with its other test layers, in `mcp-servers/<server>/tests/fuzz/`, because they call that
server's own code in-process and change with it. They need no installed stack: the database, the model gateway and
the other servers are replaced by stubs. This folder holds what the three servers share: `fuzzlib.py` (the helper
every harness imports), `fuzzrun.py` (starts a harness and reads its findings) and `fuzz_plugin.py` (the pytest
options, run folder and report).

| Harness | What it checks |
|---|---|
| `media-processing/workspace_uri` | A `workspace://` URI either is refused, or names a plain relative path inside its root |
| `media-processing/source_resolver` | A resolved file is a regular file inside the workspace, against symlinks, a FIFO and files outside it |
| `media-processing/mcp_envelope` | The protocol-version guard answers every request body up to the 4 MiB limit, without raising |
| `media-processing/http_app` | Host and Origin checks, methods, body limits, and no 5xx or internal text in a refusal |
| `media-processing/tool_arguments` | Every tool's reply is a schema-valid result or a structured error, with nothing leaked |
| `media-curation/plan_limits` | An accepted curation plan commits a job to a bounded number of windows and frames |
| `media-curation/tool_arguments` | Replies, leaks, and that refused arguments never reach the job store |
| `video-curation-search/tool_arguments` | Replies, leaks, tenant and classification filters, static SQL, and bundle limits |

End-to-end tests of an installed stack live in [`tests/`](../../tests/README.md) instead.

## Running

Each server's `tests/fuzz/test_fuzz.py` has one test per harness. Without `--fuzz-seconds` a test replays the
harness's committed seeds once, in seconds, so the server's ordinary test runs (and `./check.sh --test`, and so CI)
check them. With it, each harness fuzzes for that long and the test fails on every bug that is not already known.
CI also fuzzes every harness for 10 s (`./check.sh --fuzz 10`).

The harnesses need the server's `fuzz` dependency group (Atheris, Linux only): `uv sync --locked --group fuzz` in
the server's directory, or `./check.sh --install-only` for the environments in `.tools/envs/`. Without it a test
fails and says so.

| Task | Command |
|---|---|
| Every server, 60 s per harness | `./check.sh --fuzz 60` (from the repository root) |
| One server | `cd mcp-servers/media-curation && .venv/bin/python -m pytest tests/fuzz --fuzz-seconds 60 -n 4` |
| media-processing | `make test-fuzz` (`FUZZ_SECONDS=60` by default) |
| One harness | `... -k workspace_uri` |
| More libFuzzer processes per harness | `... --fuzz-workers 4` |
| Replay the seeds only | `... pytest tests/fuzz` (no `--fuzz-seconds`), or `FUZZ_SECONDS=0` |
| JUnit XML | `... --junitxml=fuzz.xml` (runs, coverage, corpus and findings per test) |
| Write a run's report again | `python mcp-servers/fuzzing/fuzzrun.py report .tools/fuzz/<server>/<RUN>` |

While it fuzzes, a run holds the benchmarks' host lock, so a fuzzing run and a benchmark never share a host: a
second one exits with code 4 and says who holds the lock. A replay takes no lock.

## Results

Each run writes one folder, `.tools/fuzz/<server>/<UTC time>_<commit>`. It is git-ignored, and `FUZZ_RESULTS`
moves the `.tools/fuzz` root.

| File | Content |
|---|---|
| `report.md` | A row per harness (runs, coverage, corpus size, new and known findings), then every finding and its files |
| `<harness>/fuzz.log` | libFuzzer's output |
| `<harness>/findings/` | Per distinct bug, `<id>.txt` (signature, input, traceback) and `<id>.bin` (the input); libFuzzer's own `crash-*`, `timeout-*` and `oom-*` files |
| `<harness>/outcome.json` | The numbers the report is written from |

`.tools/fuzz/<server>/corpus/<harness>/` keeps the inputs the fuzzer adds, so each run starts from the coverage the
previous one reached. Delete it to start from the committed seeds again.

A failing test names each new finding, with its input and traceback. The signature is the exception type and the
line of the server's code it came from, or the name of the invariant that broke, such as
`Violation[escapes-root]`. Run the input again by passing its file as the only corpus, from the server's directory:

```bash
cd mcp-servers/media-processing
PYTHONPATH=../fuzzing:.:src:tests .venv/bin/python \
  tests/fuzz/fuzz_workspace_uri.py ../../.tools/fuzz/media-processing/<RUN>/workspace_uri/findings/<id>.bin
```

Without `FUZZ_FINDINGS` set, the harness raises the finding with its traceback instead of recording it.
`fuzzrun.import_roots(<server directory>)` gives each server's `PYTHONPATH`: this folder, then the `pythonpath` of
the server's own pytest configuration, its `src/` and its `tests/`.

## Known findings

A bug that is found and deliberately not fixed is listed with its reason in `KNOWN` in its server's
`tests/fuzz/test_fuzz.py`. It is reported as a `KnownFinding` warning and in the report's Known column, and does not
fail the test.

| Harness | Signature | Why it stays |
|---|---|---|
| `media-processing/tool_arguments` | `Violation[sdk-validation-text-is-not-a-structured-error]` | The MCP SDK validates arguments inside `Tool.run`, before any of the server's code, and offers no hook to turn the failure into the structured error |

## Writing a harness

1. Add `mcp-servers/<server>/tests/fuzz/fuzz_<target>.py`: import the code under test inside
   `with fuzzlib.instrument_imports():`, call `fuzzlib.instrument_all()`, define `test_one_input(data: bytes)`, and
   end with `if __name__ == "__main__": fuzzlib.main(test_one_input, allowed=(...))`. `allowed` lists the
   exceptions that are a correct refusal; anything else is a finding. Raise `fuzzlib.violation("<name>", detail)`
   for an invariant that breaks.
2. Add a few seeds to `mcp-servers/<server>/tests/fuzz/corpus/<target>/`: valid inputs, and the edge cases worth
   starting from. Keep them small; the fuzzer grows its own corpus beside the results.
3. `test_fuzz.py` finds every `fuzz_*.py` in its folder, so the harness runs from then on.
4. When you fix a finding, copy its `.bin` into the seeds, so every test run keeps checking it.

`tests/test_fuzzrun.py` in this folder tests the runner itself; `./check.sh --test` runs it.
