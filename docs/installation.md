# Media AI Framework software stack: installation

`installation.sh`, in the repository root, installs the whole platform on one host. That covers a
LiteLLM model gateway with local CPU models, the MCP servers in `mcp-servers/`, the control plane,
and optionally Langflow and pgAdmin. This guide covers what the host needs, how to run the script,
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

## What to expect

- **Progress:** the script runs 12 numbered steps and prints a `✔` line as each check passes. It
  stops at the first failure and prints the reason.
- **First run:** it downloads every image and model, which **can take over an hour**, and much
  longer for the largest models. The wait for models gives up after 90 minutes, or 12 hours when a
  30B model is picked. Set your own limit with `WAIT_SECS=<seconds> ./installation.sh`.
- **Created next to the script:** it fetches and patches `enterprise-agent-toolkit/`, and it writes
  generated secrets to `.env` files. All of these are gitignored; never commit them.
- **When it finishes:** it prints a summary of every address, the picked models, memory and disk
  use, and any warnings. Open the control plane at `http://127.0.0.1:8080`.
- **Healthy state:**
  - `docker ps --format 'table {{.Names}}\t{{.Status}}'` shows every service as `(healthy)`.
  - `mcp-servers-video-curation-search-schema-1` is a one-shot job, so `Exited (0)` is expected.
- **Re-runs:** a re-run asks nothing, keeps all settings and takes a few minutes on a healthy
  host. To pick the models again, run `./installation.sh --models`.
- **Ports:**
  - Langflow, pgAdmin, the MCP servers and the control plane listen on `127.0.0.1` only. Reach them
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
