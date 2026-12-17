# Benchmarks

`scenarios/bench/` measures an installed stack: how long curation takes, how fast the agent answers, how fast each
model engine is, how much CPU and memory bandwidth each step uses, and how good the answers, captions, transcripts
and search results are. The library behind it is `src/maif_bench/`. It runs with plain pytest on the host, next to
the end-to-end scenarios, and uses the same configuration (see the README's Configuration section).

## Before a run

- **Install the stack with the measuring options:** `IMF_DETERMINISTIC=1 IMF_CALL_LOG=1 ./installation.sh`. The
  first makes the LLM and Whisper decode at temperature 0, so answers can be compared. The second makes
  media-curation log one line per upstream call, which the curation timeline is built from. A benchmark that needs
  an option that is off fails and names the fix.
- **Add the Ultralytics YOLO models:** the curation step runs the `full` plan, which detects objects, and the
  detector is not in the default model bundle (it is AGPL-3.0). Run
  `make -C mcp-servers/media-processing prepare-models MODELS=ultralytics`, then
  `docker compose -f mcp-servers/docker-compose.yaml restart media-processing`.
- **A quiet host.** Every step checks that nothing outside the stack used more than 2 cores, or 2 % of the host's
  CPUs if that is more, and that no engine received requests the benchmark did not send. A step that fails either
  check is reported as invalid, with the processes that caused it. A step is also invalid when the measured
  engine's busy threads wait for a CPU more than 0.5 % of their run time: another process waits on, or runs on, the
  engine's CPUs, which slows the engine even when that process uses only a few cores. Busy threads are those that
  did at least 1 % of the engine's work in the step; a thread that barely runs waits behind the engine's own threads
  (vLLM's gloo threads share a CPU with a compute thread), not behind another process. A step in which those threads
  ran less than 1 core-second is not judged: the ratio is noise on so little, so it is reported with no verdict.
  A benchmark holds the stack lock that end-to-end sessions take (`inputs/.maif-test.lock`), so the two never run on
  one stack at once, and a host lock, so two benchmark runs on one host never overlap.
- **Linux with cgroup v2.** Every container needs its own cgroup: rootful Docker, or rootless Docker with systemd
  delegation. The benchmark refuses other hosts (exit 4).
- **A relay to the model servers.** They are on an internal network and publish no port, so for the run the
  benchmark starts one relay container per engine (`relay_image` in `src/maif_bench/contracts.yaml`), published on
  `127.0.0.1`, and removes it at the end. The engines themselves are not changed.
- **Optional:** `perf` for memory bandwidth and cache misses, either as the user (`kernel.perf_event_paranoid` <= 0)
  or through `sudo -n perf`. Without it these numbers are marked absent, and everything else is measured.

## Running

From `tests/`, once: `uv sync --extra bench`.

| Task | Command |
|---|---|
| Everything, in order | `uv run pytest scenarios/bench -q` |
| From a freshly restarted stack | `MAIF_BENCH_RESTART_STACK=1 uv run pytest scenarios/bench -q` |
| One step | `uv run pytest scenarios/bench/test_20_llm.py -q` |
| One agent question | `uv run pytest "scenarios/bench/test_90_ask.py::test_ask[T2.1]" -q` |
| A 30-second check of the host and stack | `uv run pytest scenarios/bench/test_10_idle.py -q` |
| Write a run's report again | `uv run python -m maif_bench report results/<RUN>` |
| Compare two runs, for example one per branch | `uv run python -m maif_bench report results/<A> results/<B> --out compare.md` |

The steps run in file order:

1. idle;
2. LLM prefill and decode;
3. vision and the 30-frame caption check;
4. speech, embedding and reranking;
5. curation of the 90-second test clip;
6. search: 12 probes;
7. the 4 agent questions.

Search and the questions need the clip indexed: they skip when no curation ran.

The vision engine answers a request it has already answered from a cache. The 8 speed images are new every run, so
their seconds per image is an engine speed. The caption check sends the same 30 frames every run, so a second run on
the same stack would read cached answers: that step reports caption accuracy only, no speed. Curation sends the same
clip's frames every run too: time it from a freshly restarted stack (`MAIF_BENCH_RESTART_STACK=1`), as a later
curation on the same stack takes most captions from the cache.

The test clip and its caption frames are cut from the film's official release on first use and cached. Two
variables move them: `MAIF_BENCH_CACHE` sets the cache directory, and `MAIF_BENCH_MEDIA` gives a mirror directory or
URL.

## Results

Each run writes one folder, `results/<UTC time>_<commit>`. It is git-ignored, and `MAIF_BENCH_RESULTS` moves it.

| File | Content |
|---|---|
| `report.md` | The tables, with absent and invalid values marked, and `figures/curation-timeline.svg` and `figures/answer-split.svg` |
| `manifest.json` | What was measured: the commit and any uncommitted changes, images, engine settings (secret flag values masked), models, host, product options, perf mode and version, and what was absent |
| `records.jsonl` | One line per step: its times, requests and work |
| `readings.jsonl.gz` | The raw counters at both ends of each step: CPU time per container, process CPU, engine counters, perf totals |
| `series.jsonl.gz` | A once-a-second sample of the whole run |

Every number in the report is computed from these files when the report is written. A fixed formula therefore only
needs `report` again, not a new run.

Exit codes are pytest's:

- **0:** every step valid.
- **1:** a step failed or was invalid; the output names it and why.
- **2:** interrupted; the current step is recorded as failed.
- **4:** refused before measuring: the lock is held, the host cannot be measured, or `-n` was given.

## Reading the numbers

- **One run has noise.** On a 2-socket Xeon 6767P, repeated runs of the same deployment differed by about:
  - 1-2 % for curation time, LLM speed and captioner speed;
  - 4 % for the answer-time mean;
  - up to a third for the first-searchable moment.

  Compare runs, not single numbers.
- **Request latencies are timed from the moment the HTTP client exists until the response's last byte.** The
  client's own setup is not included: it depends on the host's OpenSSL, not on the stack.
- **When perf counted less than 90 % of a container's CPU time** in a step, that container's cache numbers, and the
  step's memory bandwidth, carry a note saying how much it counted.
- **With speculative decoding** (`--speculative-config`), vLLM's own time per token counts a decoding step of
  several tokens. The cross-check against the client then compares the time to the first token only.
