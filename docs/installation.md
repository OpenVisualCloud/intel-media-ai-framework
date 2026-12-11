# Media AI Framework software stack: installation

`installation.sh`, in the repository root, installs the whole platform on one host. That covers a
LiteLLM model gateway with local CPU models, the MCP servers in `mcp-servers/`, the control plane,
and Langflow (with the demo UI). This guide covers what the host needs, how to run the script,
and what a good install looks like. Use it to check that a change still installs.

The model choices and the MCP tools change over time. The script itself lists the current models
when it asks, and it prints every address at the end.

## Prerequisites

- **Host:** Ubuntu with `sudo`, and an Intel Xeon CPU with AMX. The default models need about
  88 GB RAM (120 GB with the recommended 32 GB Workload Runway) and 47 GB of free disk where Docker
  stores its data. After the models are picked, step 4 prints a table of the memory and disk each one
  needs against what the host has, and warns when the host has less; the install goes on anyway.
  Memory is each model's measured need plus its KV cache (`VLLM_CPU_KVCACHE_SPACE`); a model already
  downloaded needs no disk.
- **Software:** nothing beyond the host. The script installs what is missing, asking first and using
  `sudo apt-get`: `git`, `curl`, `make`, `python3`, `openssl`, and Docker Engine with Compose v2 from
  Docker's apt repository (it needs **2.24.4 or newer**; an older Compose stops the script). It adds you
  to the `docker` group and carries on under it; log out and back in before running `docker` yourself.
  It installs `yq` and `uv` into `~/.local/bin`. Node and pip are not needed on the host.
- **Network:** outbound IPv4 access to Hugging Face, Docker Hub, GitHub, PyPI, the npm registry,
  astral.sh and storage.openvinotoolkit.org.
  - **Behind a proxy:** the script asks for the proxy once and offers your login environment's proxy
    as the default. It configures Docker with `sudo`, which restarts Docker once. It does not
    configure `apt`; its `apt-get` runs pass the proxy on through `sudo`.
- **Hugging Face token:** optional. The models are public; a token only avoids rate limits.

## Install

Run as your normal user, not root:

```bash
# behind a proxy, export https_proxy first so git can reach GitHub
git clone https://github.com/intel-innersource/applications.media.ai.framework.git
cd applications.media.ai.framework
git checkout <branch>    # only to test a branch that is not merged yet
./installation.sh
```

`./installation.sh --help` lists the options and environment variables.

On the first run the script asks for:

- the proxy;
- a Hugging Face token (Enter skips);
- the models, one checkbox menu per category: ↑/↓ to move, Space to check, Enter when done. Each
  category needs at least one model, so 5 to 10 models in all. Each option is tagged throughput
  (processing speed and capacity: more work per unit time) or quality (output accuracy, possibly
  at lower throughput or higher latency); the first option, throughput, is the default.
  When a category has more than one picked, the MCP servers use the first one.

| Category | Throughput-oriented | Quality-oriented |
|---|---|---|
| Reasoning | `RedHatAI/Qwen3.5-9B-quantized.w8a8` | `Qwen/Qwen3-30B-A3B` |
| Embedding | `BAAI/bge-m3` | `BAAI/bge-m3` |
| Reranker | `BAAI/bge-reranker-base` | `BAAI/bge-reranker-v2-m3` |
| ASR | `openai/whisper-small`, `openai/whisper-large-v3-turbo` (2-3x faster than large-v3) | `openai/whisper-large-v3` |
| VLM | `microsoft/Florence-2-base` | `Qwen/Qwen3-VL-30B-A3B-Instruct` |

Without a terminal it takes the default models. To pick models without the menu, set
`IMF_MODELS=<model>,<model>` for the categories you want to change.

`IMF_DETERMINISTIC=1 ./installation.sh` makes the chat, vision and Whisper engines decode at
temperature 0 (vLLM's `--override-generation-config`), for repeatable answers. The choice is saved in
`enterprise-agent-toolkit/docker/config.cfg`, so later runs keep it; `IMF_DETERMINISTIC=0` turns it off.
`IMF_CALL_LOG=1` is kept the same way: it sets `CURATION_CALL_LOG=1` in `mcp-servers/.env`, so
media-curation logs one JSON line per upstream call (see `mcp-servers/media-curation/README.md`).

Each kind of model gets its own CPUs, worked out from the host on every run. On a host used only for the Media AI
Framework there is nothing to set; to run it on part of a host, see [Choosing the CPUs](#choosing-the-cpus).

## Choosing the CPUs

By default the script uses every CPU of the host and gives each model engine its own share. Read this section when
only part of the host is for the Media AI Framework, or to check where the models run.

### 1. Look at the host

```bash
lscpu | grep -E '^(Socket|Core|Thread|NUMA node)'
```

On a two-socket host with 64 cores per socket, it prints:

```text
Thread(s) per core:  2
Core(s) per socket:  64
Socket(s):           2
NUMA node(s):        2
NUMA node0 CPU(s):   0-63,128-191
NUMA node1 CPU(s):   64-127,192-255
```

Here each NUMA node is one socket with its own memory; some hosts split a socket into several nodes. With two
threads per core, CPU `n` and CPU `n+128` here are the two threads of one core.

### 2. Pick the CPUs

- **Give it the CPUs no other work uses.** If other jobs on the host are pinned to CPUs, leave those out: even
  three busy threads of another job on the reasoning model's cores made it 4 times slower in our tests.
- **Give whole cores:** both threads of each core, for example `0-31` together with `128-159`.
- **Prefer a whole NUMA node, or more.** The reasoning model's speed is set by the memory bandwidth of its node,
  and the other models then fit beside it.
- **More cores make curation faster;** the reasoning model needs one node.

How much each size gives, measured on a host with two Intel Xeon 6767P (64 cores per socket) curating the
90-second test video with the benchmarks in `tests/scenarios/bench/`. The whole-host row is the median of 7 runs, the
others are one run each. Other CPUs give other numbers:

| CPUs for the Media AI Framework | Video fully searchable | First searchable | Reasoning model | Short answers |
|---|---|---|---|---|
| The whole host: 2 sockets, 128 cores | 43 s | 3 s | 43 tokens/s | 7-16 s |
| One socket: 64 cores, `0-63,128-191` | 48 s | 15 s | 43 tokens/s | 7-16 s |
| Half a socket: 32 cores, `0-31,128-159` | 66 s | 20 s | 38 tokens/s | 10-23 s |
| A quarter of a socket: 16 cores, `0-15,128-143` | 103 s | 25 s | 27 tokens/s | 12-26 s |

- **For the full performance, give it the whole host:** run the script without `IMF_CPUS`. A second socket mainly
  speeds up curation and search; the reasoning model already runs at its full speed on one socket.
- **One socket is the best share of a shared host:** curation takes about 10 % longer, and answers are as fast.
- **Below one socket, everything slows down.** Against the whole host, half a socket answers about 1.4 times slower
  and curates 1.5 times slower; a quarter answers about 1.7 times slower and curates 2.4 times slower.
- **16 cores with their second threads is the smallest set the script splits;** below that, or with first threads
  only (such as `0-63` here), every engine shares the whole set, and the script warns.

### 3. Install with them

```bash
IMF_CPUS=0-63,128-191 ./installation.sh      # one socket of the host above
```

- Only `IMF_CPUS` is saved, in `enterprise-agent-toolkit/docker/config.cfg`, so later runs keep it.
  `IMF_CPUS= ./installation.sh` (empty) clears it, and `IMF_CPUS=auto` turns the placement off, leaving vLLM's own.
- Without `IMF_CPUS`, the script splits the CPUs it may run on itself. So starting it under
  `taskset -c 0-63,128-191`, or in a cgroup with a cpuset, places the engines the same way, but for that run only:
  nothing is saved, and a later run from an unrestricted shell spreads the engines over the whole host again.
- An `IMF_CPUS` that is not a list of this host's online CPUs stops the script with the reason, before anything is
  saved. So does any `IMF_CPUS` other than `auto` when `lscpu` is missing, as the script cannot check it.
- A re-run with other CPUs recreates exactly the engines whose CPUs changed.

### 4. Check the placement

The script prints the CPUs of each engine, for example on the whole host above:

```text
✔ engine CPUs: LLM=64-127 VLM=0-63 ASR=192-223 EMB=224-239 RR=240-255
```

- `LLM` is the reasoning model and `VLM` the vision model (Florence-2 by default).
- `ASR` is Whisper, `EMB` the embedder and `RR` the reranker.

### How the CPUs are shared

- **The reasoning model** gets the first thread of each core of one NUMA node: the node with the most cores in the
  set, and of equal ones the highest-numbered.
- **When the other nodes in the set have enough cores,** as many as 3/4 of the reasoning model's second threads, the
  vision model gets the first threads of all of them. Whisper, the embedder and the reranker share the second
  threads of the reasoning model's cores: 1/2, 1/4 and 1/4. With sub-NUMA clustering a socket has several nodes; the
  reasoning model keeps one, as vLLM keeps its memory on one node.
- **Otherwise,** the vision model, Whisper, the embedder and the reranker share the second threads of the reasoning
  model's node: 3/4, 1/8, 1/16 and 1/16. The vision model also gets the first threads of the other nodes' cores
  in the set: with `IMF_CPUS=0-95,128-223` on the host above, `VLM 64-95,128-175`.
- **The CPUs no engine gets are left to the rest of the stack:** the second threads of the other nodes (128-191 on
  the whole host above), and the CPUs outside the set.
- **Two models picked in one category share its CPUs:** both reasoning models, several ASR models, or
  Florence-2 and Qwen3-VL.
- **Florence-2 captions on one worker process per 4 of its CPUs,** at most one per 2 GB of its 32 GB memory limit,
  so at most 15 (`plugins/florence2/pool.py`). The script gives it its CPUs as `FLORENCE_CPUS`.
- **When the set cannot be split,** because the reasoning model's node has fewer than 16 second threads in it (no
  second threads, or too few cores), the script warns, and:
  - with `IMF_CPUS` or `taskset` leaving CPUs out, every engine shares the whole set;
  - on the whole host, the engines keep vLLM's own binding, on every CPU. So they do when `lscpu` is missing and
    `IMF_CPUS` is not set.

The setting places the model engines only, which do nearly all the work. The MCP servers, Langflow, the databases
and the UIs use little CPU and may run on any CPU: rootless Docker ignores CPU limits on containers. The setting
does not limit memory: step 4's table shows what each model needs.

## What to expect

- **Progress:** the script runs 13 numbered steps and prints a `✔` line as each check passes. It
  stops at the first failure and prints the reason.
- **First run:** it downloads every image and model, which **can take over an hour**, and much
  longer for the largest models. The wait for models gives up after 90 minutes, or 12 hours when a
  30B model is picked. Set your own limit with `WAIT_SECS=<seconds> ./installation.sh`.
- **Created next to the script:** it fetches and patches `enterprise-agent-toolkit/`, and it writes
  generated secrets to `.env` files. All of these are gitignored; never commit them.
- **Control plane settings:** `ui/control-plane/.env` is written on the first run. Later runs only
  add keys it lacks and never change existing values. After editing it, apply the change with
  `docker compose -f compose.yaml -f compose.host-network.yaml up -d` in `ui/control-plane/`.
- **When it finishes:** it prints a summary of every address, the picked models, memory and disk
  use, and any warnings. Open the control plane at `http://127.0.0.1:8080` and sign in as `admin`
  with the password `IMF_CP_PASSWORD` from `ui/control-plane/.env` (generated on the first run).
- **Healthy state:**
  - `docker ps --format 'table {{.Names}}\t{{.Status}}'` shows every service as `(healthy)`.
  - `mcp-servers-video-curation-search-schema-1` is a one-shot job, so `Exited (0)` is expected.
  - The end-to-end smoke scenarios pass: `.tools/envs/tests/bin/pytest tests/scenarios/e2e -m smoke` (after
    `./check.sh --install-only`). See [`tests/README.md`](../tests/README.md) for the full suite.
- **LiteLLM MCP gateway:** LiteLLM proxies the three MCP servers as `video_curation_search`,
  `media_processing` and `media_curation` at `http://127.0.0.1:4000/<name>/mcp` (header
  `x-litellm-api-key: Bearer <master key>`). LiteLLM prefixes each tool with the server name, for
  example `media_processing-list_workspace_inputs`. Tool calls time out after 720 s
  (`LITELLM_MCP_CLIENT_TIMEOUT`). Other MCP servers you add to LiteLLM are left alone.
- **Langflow defaults:** the three MCP servers are registered twice.
  `mcp-search`, `mcp-media` and `media-curation` connect directly. `mcp-search-litellm`,
  `mcp-media-litellm` and `media-curation-litellm` go through LiteLLM, and the default flow uses
  these. Langflow also limits each tool call to 720 s (`LANGFLOW_MCP_TOOL_EXECUTION_TIMEOUT`, in
  `ui/langflow/compose.yaml`). The Agent's `max_iterations` is 5000. The vLLM model provider is enabled and points at
  LiteLLM (`VLLM_API_BASE`, `VLLM_API_KEY`), so the model menus list LiteLLM's models. Project
  `Intel Media AI Framework` holds `Default_Media_Curation_Flow` (`ui/langflow/flows/`). The flow
  and Langflow's default model (unless you set one) use the first Reasoning model. Every run resets
  the MCP servers and the provider. The flow is imported
  only once, so your edits survive a re-run. Delete the flow to get the default back.
- **Demo UI:** a container (`imf-demo-ui`, from `ui/demo/`) serves the
  demo at `http://127.0.0.1:5173`. It runs `Default_Media_Curation_Flow` through a Langflow API key
  named `imf-demo-ui`, shows the frames indexed in Postgres, and lists LiteLLM's models. Every run
  rewrites the keys it owns in `ui/demo/.env` (flow ID, API keys, Postgres password, tenant). A new
  API key is created only when the stored one stops working. See `ui/demo/README.md`.
- **Re-runs:** a re-run asks nothing, keeps all settings and takes a few minutes on a healthy
  host. To pick the models again, run `./installation.sh --models`. To remove the install, see [Uninstall](#uninstall).
- **Ports:**
  - Langflow, the MCP servers, the control plane and the demo UI listen on `127.0.0.1` only. Reach them
    over an SSH tunnel, e.g. `ssh -L 8080:127.0.0.1:8080 <host>`.
  - LiteLLM (4000) and the model ports listen on every interface. The model ports have no
    authentication, so firewall them on a shared network.

## Validating on a host that already runs the platform

Validate on a fresh host where you can. An install from another checkout uses the same container
and Compose project names, so this checkout takes those containers over.

It also takes over that install's Docker volumes, including the database volume
`docker_postgres-data`. Postgres sets its passwords only when it first creates that volume, so they are the
ones in the other checkout's `enterprise-agent-toolkit/docker/vault.yml`. If they differ from this checkout's,
the script stops before the services need the database:

- with no `vault.yml` in this checkout yet: `vault.yml is missing, and a new one would not match agentic-postgres's
  passwords`, before it writes a new one;
- otherwise, right after it starts Postgres: `agentic-postgres refuses the vault.yml password of <roles>`. It checks
  the `postgres`, `litellm` and `agentuser` roles over the container network.

Both messages name the two ways out. To keep the data, copy the other checkout's `enterprise-agent-toolkit/docker/vault.yml`
into this one and run the script again. To start afresh, run `./installation.sh --uninstall`, which **deletes the
databases**, then run the script again.

The search index's database schema may also have changed. If it has,
`mcp-servers-video-curation-search-schema-1` exits with code 4 instead of 0. To fix it, recreate
the index database, then re-run the script. **This deletes the search index:**

```bash
docker exec agentic-postgres psql -U postgres -c 'DROP DATABASE agentdb WITH (FORCE)' \
  -c 'CREATE DATABASE agentdb OWNER agentuser' -c 'REVOKE CONNECT ON DATABASE agentdb FROM PUBLIC'
```

## Uninstall

```bash
./installation.sh --uninstall            # lists what it removes, then asks
./installation.sh --uninstall --purge    # the model caches too
./installation.sh --uninstall --yes      # without asking (e.g. in a script; needed without a terminal)
```

It removes the install from whichever checkout made it. Docker resources are matched by name, not by checkout:

- **Containers:** every `agentic-*` (LiteLLM, the vLLM engines, Florence-2, Postgres, Redis), `mcp-servers-*` and
  `imf-*` (control plane, demo UI, Langflow, pgAdmin) container, with the anonymous volumes they own.
- **Networks:** `docker_agentic-net` and `mcp-servers_mcp-net`.
- **Data volumes:** the databases and the search index (`docker_postgres-data`, `docker_redis-data`,
  `mcp-servers_pgvector-data`), Langflow's flows (`imf-langflow_langflow-data`), pgAdmin's settings
  (`imf-pgadmin_pgadmin-data`) and the toolkit's unused `docker_flowise-data`, `docker_clickhouse-data` and
  `docker_minio-data`. **None of this can be recovered.**
- **Model caches, only with `--purge`:** `docker_vllm-model-cache-*`, `docker_vllm-models` and
  `docker_florence2-model-cache`, and the host folder the models download to (`$IMF_HF_CACHE`, default
  `~/.cache/imf-models`). Without `--purge` they stay, so a reinstall does not download the models again.

It keeps:

- **The images.** `docker image prune -a` frees their disk once nothing else uses them.
- **The files in the checkout.** These are `enterprise-agent-toolkit/` (with `docker/vault.yml`, `docker/config.cfg`
  and `docker/.env`), `mcp-servers/.env`, `ui/control-plane/.env`, `ui/demo/.env` and
  `mcp-servers/media-processing/.models`. A later `./installation.sh` reuses them and asks nothing. The new, empty
  database takes its passwords from the kept `vault.yml`. Delete these files as well for a first-run install,
  which asks every question again.

## Secure configuration

For secure configuration follow the document [security.md](security.md)
