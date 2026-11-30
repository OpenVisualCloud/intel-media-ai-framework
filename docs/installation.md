# Media AI Framework software stack: installation

`installation.sh`, in the repository root, installs the whole platform on one host. That covers a
LiteLLM model gateway with local CPU models, the MCP servers in `mcp-servers/`, the control plane,
and optionally Langflow (with the demo UI) and pgAdmin. This guide covers what the host needs, how to run the script,
and what a good install looks like. Use it to check that a change still installs.

The model choices and the MCP tools change over time. The script itself lists the current models
when it asks, and it prints every address at the end.

## Prerequisites

- **Host:** Ubuntu with `sudo`, and an Intel Xeon CPU with AMX. The default models are sized for
  about 250 GB RAM and 150 GB of free disk where Docker stores its data. The script warns when the
  host has less. Larger models need more.
- **Docker:** Docker Engine with Compose v2 **2.24.4 or newer**, and your user in the `docker`
  group. If Docker is missing, the script offers to install it, then asks you to log out and back
  in (or run `newgrp docker`) and run it again.
- **Tools:** `git`, `curl`, `make`, `python3` and `openssl`. If any is missing, the script prints
  the `apt-get` command to install it. It installs `yq` and `uv` into `~/.local/bin` itself.
  Node and pip are not needed on the host.
- **Network:** outbound IPv4 access to Hugging Face, Docker Hub, GitHub, PyPI, the npm registry,
  astral.sh and storage.openvinotoolkit.org.
  - **Behind a proxy:** the script asks for the proxy once and offers your login environment's proxy
    as the default. It configures Docker with `sudo`, which restarts Docker once. It does not
    configure `apt`.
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

On the first run the script asks for:

- the proxy;
- a Hugging Face token (Enter skips);
- whether to install Langflow;
- whether to install pgAdmin;
- the models, one checkbox menu per category: ↑/↓ to move, Space to check, Enter when done. Each
  category needs at least one model, so 5 to 10 models in all. The first option is the default. When
  a category has two, the MCP servers use the first one.

Without a terminal it takes the default models. To pick models without the menu, set
`IMF_MODELS=<model>,<model>` for the categories you want to change.

`IMF_DETERMINISTIC=1 ./installation.sh` makes the chat, vision and Whisper engines decode at
temperature 0 (vLLM's `--override-generation-config`), for repeatable answers. The choice is saved in
`enterprise-agent-toolkit/docker/config.cfg`, so later runs keep it; `IMF_DETERMINISTIC=0` turns it off.
`IMF_CALL_LOG=1` is kept the same way: it sets `CURATION_CALL_LOG=1` in `mcp-servers/.env`, so
media-curation logs one JSON line per upstream call (see `mcp-servers/media-curation/README.md`).

The models run on their own CPUs. The reasoning model gets the physical cores of the highest-numbered NUMA node. On
a host with a second node, the VLM gets the physical cores of that node, and Whisper, the embedder and the reranker
share the second threads of the reasoning model's cores (1/2, 1/4 and 1/4). On one node, the VLM, Whisper, the
embedder and the reranker share those second threads (3/4, 1/8, 1/16 and 1/16). The script works the CPUs out
from `lscpu` on each run and prints them; without SMT, with fewer than 16 second threads in the node, or when
`lscpu` cannot tell, the engines keep vLLM's automatic binding.

When only part of the host is for the Media AI Framework, give the CPUs it may use: `IMF_CPUS=0-63,128-191
./installation.sh`, or start the script under `taskset -c` or in a cgroup with a cpuset; without `IMF_CPUS` it
splits only the CPUs it may run on itself. `IMF_CPUS=auto` turns the binding off. The choice is kept in
`enterprise-agent-toolkit/docker/config.cfg` for later runs; `IMF_CPUS=` clears it. A set too small to split is
shared by all the engines.

Florence-2, the default VLM, captions on worker processes, one per 4 of the VLM's CPUs and at most one per 2 GB
of its 32 GB memory limit (`plugins/florence2/pool.py`); the installer gives it those CPUs as `FLORENCE_CPUS`.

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
  use, and any warnings. Open the control plane at `http://127.0.0.1:8080`.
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
- **Langflow defaults** (when Langflow is installed): the three MCP servers are registered twice.
  `mcp-search`, `mcp-media` and `media-curation` connect directly. `mcp-search-litellm`,
  `mcp-media-litellm` and `media-curation-litellm` go through LiteLLM, and the default flow uses
  these. Langflow also limits each tool call to 720 s (`LANGFLOW_MCP_TOOL_EXECUTION_TIMEOUT`, in
  `ui/langflow/compose.yaml`). The Agent's `max_iterations` is 5000. The vLLM model provider is enabled and points at
  LiteLLM (`VLLM_API_BASE`, `VLLM_API_KEY`), so the model menus list LiteLLM's models. Project
  `Intel Media AI Framework` holds `Default_Media_Curation_Flow` (`ui/langflow/flows/`). The flow
  and Langflow's default model (unless you set one) use the first Reasoning model. Every run resets
  the MCP servers and the provider. The flow is imported
  only once, so your edits survive a re-run. Delete the flow to get the default back.
- **Demo UI** (when Langflow is installed): a container (`imf-demo-ui`, from `ui/demo/`) serves the
  demo at `http://127.0.0.1:5173`. It runs `Default_Media_Curation_Flow` through a Langflow API key
  named `imf-demo-ui`, shows the frames indexed in Postgres, and lists LiteLLM's models. Every run
  rewrites the keys it owns in `ui/demo/.env` (flow ID, API keys, Postgres password, tenant). A new
  API key is created only when the stored one stops working. See `ui/demo/README.md`.
- **Re-runs:** a re-run asks nothing, keeps all settings and takes a few minutes on a healthy
  host. To pick the models again, run `./installation.sh --models`.
- **Ports:**
  - Langflow, pgAdmin, the MCP servers, the control plane and the demo UI listen on `127.0.0.1` only. Reach them
    over an SSH tunnel, e.g. `ssh -L 8080:127.0.0.1:8080 <host>`.
  - LiteLLM (4000) and the model ports listen on every interface. The model ports have no
    authentication, so firewall them on a shared network.

## Validating on a host that already runs the platform

Validate on a fresh host where you can. An install from another checkout uses the same container
and Compose project names, so this checkout takes those containers over.

The search index's database schema may also have changed. If it has,
`mcp-servers-video-curation-search-schema-1` exits with code 4 instead of 0. To fix it, recreate
the index database, then re-run the script. **This deletes the search index:**

```bash
docker exec agentic-postgres psql -U postgres -c 'DROP DATABASE agentdb WITH (FORCE)' \
  -c 'CREATE DATABASE agentdb OWNER agentuser' -c 'REVOKE CONNECT ON DATABASE agentdb FROM PUBLIC'
```

## Secure configuration

For secure configuration follow the document [security.md](security.md)
