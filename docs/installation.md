# Media AI Framework: Installation

## Before You Begin

Review the security guide [Choose and Prepare the Host](docs/security.md#1-choose-and-prepare-the-host)
and [Run the Installer Safely](docs/security.md#2-run-the-installer-safely) before proceeding with the installation.

## Install

Clone the repository and run the `installation.sh` script. To list all available installation options,
run `./installation.sh --help`.

```bash
# If the system is behind a proxy, export https_proxy first
# Run this if the system does not have git installed:
#   sudo apt update && sudo apt install -y git
git clone https://github.com/intel-innersource/applications.media.ai.framework.git
cd applications.media.ai.framework

# List installation options
./installation.sh --help

# Run the installation script with default options
./installation.sh
```

| Setting | Purpose |
| :--- | :--- |
| `--models` | Opens the model menu again to change models after the initial setup. |
| `IMF_MODELS=<model>,<model>` | Selects models directly and skips the menu for those categories. |
| `IMF_CPUS=<cpulist>` | Pins model engines to specific CPUs. Use `auto` for vLLM defaults, or `IMF_CPUS=` to clear. You may refer to [Hardware Optimization](hardware_optimization.md) for guidance on CPU selection. |
| `IMF_DETERMINISTIC=1` | Sets chat, vision, and Whisper temperature to `0` for repeatable results. Required for [benchmarks](../tests/docs/benchmarks.md). Use `0` to turn off. |
| `IMF_CALL_LOG=1` | Logs one JSON line per upstream call (`CURATION_CALL_LOG=1` in `mcp-servers/.env`). Required for [benchmarks](../tests/docs/benchmarks.md). Use `0` to turn off. |
| `WAIT_SECS=<seconds>` | Max wait time for models to start. Default: 90 minutes (12 hours when a 30B model is selected). |

### Usage Examples

```bash
# Change models on an existing setup
./installation.sh --models

# Pick quality reasoning and vision models without the menu
IMF_MODELS=Qwen/Qwen3-30B-A3B,Qwen/Qwen3-VL-30B-A3B-Instruct ./installation.sh

# Pin models to one CPU socket
IMF_CPUS=0-63,128-191 ./installation.sh

# Prepare for benchmarks in tests/scenarios/bench/
IMF_DETERMINISTIC=1 IMF_CALL_LOG=1 ./installation.sh

# Wait up to 3 hours for model downloads
WAIT_SECS=10800 ./installation.sh
```

## Step-by-step guide

1. **Set proxy:** Enter your proxy URL if needed. Your shell proxy settings are used by default.

   ![Corporate Proxy Setup Prompt](images/installation-1.png)

2. **Dependency Installation Prompt:** The installer needs Ubuntu with `sudo`. If `git`, `curl`, `make`, `python3`,
   `openssl` or Docker Engine is missing, it offers to install them (Docker from Docker's official apt repository),
   asking for your `sudo` password, and continues on its own. Log out and back in before running `docker` yourself.

   ![Install Docker Prompt](images/installation-2.png)

3. **Add Hugging Face token (optional):** A token helps avoid download rate limits. Enter a token, or press **Enter**
   to skip. See
   [Hugging Face security tokens](https://huggingface.co/docs/hub/security-tokens).

   ![Hugging Face Token Prompt](images/installation-5.png)

4. **Pick optional apps:** Choose whether to install Langflow and pgAdmin. Both are required for the demo.

   ![Install Langflow and pgAdmin Prompt](images/installation-6.png)

5. **Select models:** Pick at least one model in each category.

    > **Space needed:** The [throughput-oriented models](getting-started.md#25-list-of-models) will be used by default and
    > need about **88 GB free RAM**
    > including KV cache and
    > **47 GB free disk space** in the Docker data directory. The script checks both and prompts a warning if space is low.

   ![Interactive Model Selection Menu](images/installation-7.png)

6. **Model downloading:** Model download status and resource check.

   ![Model Download status and Resource Check](images/installation-8.png)

7. **Wait for setup:** Wait for images and models to download and start. The first run **can take over an hour depending
    on your network speed**.

   ![Installation Summary and Completed Endpoints](images/installation-9.png)

8. **Verify containers:** Check that the containers are running:

    ```bash
    docker ps --format 'table {{.Names}}\t{{.Status}}'
    ```

    ![Docker ps Container Verification](images/installation-10.png)

## Open the UIs

Verify by opening these links on the web browser and the installation steps are complete. From a remote computer,
forward the ports over SSH first:

```bash
ssh -L 8080:localhost:8080 -L 5173:localhost:5173 -L 7860:localhost:7860 -L 4000:localhost:4000 -L 5050:localhost:5050 <username>@<remote-server-ip>
```

- **Control Plane:** <http://127.0.0.1:8080>
- **Demo UI:** <http://127.0.0.1:5173>
- **Langflow:** <http://127.0.0.1:7860>
- **LiteLLM:** <http://127.0.0.1:4000>
- **pgAdmin:** <http://127.0.0.1:5050>

Control Plane Dashboard:
![Control Plane Dashboard](images/installation-11.png)

Langflow UI:
![Langflow UI Main Page](images/installation-12.png)

Langflow UI Graph Composer:
![Langflow UI Graph Composer](images/langflow-understanding-the-graph-1.png)

Demo UI:

![Demo UI](images/demo-opening-the-application.png)

## Expected results and notes

- **Healthy containers:** Every service in `docker ps` shows `(healthy)`, except
  `mcp-servers-video-curation-search-schema-1`, a one-time setup job that shows `Exited (0)`.
- **Ready services:** Models and the three MCP servers are registered in LiteLLM and Langflow.
- **Demo UI:** The `imf-demo-ui` container serves the demo at `http://127.0.0.1:5173` and runs
  `Default_Media_Curation_Flow`. Each run refreshes its settings in `ui/demo/.env`. See
  [ui/demo/README.md](../ui/demo/README.md).
- **Default flow:** Langflow loads `Default_Media_Curation_Flow` in the `Intel Media AI Framework` project for the
  Demo UI. Your edits are kept on re-runs. Delete the flow and run `./installation.sh` again to reset it.
- **Sign-in:** Sign in as `admin`: the `.env` generated in `ui/control-plane` and `ui/demo` contain the credentials for
  the control plane and Demo UI.
- **Control plane settings:** `ui/control-plane/.env` is written on the first run. Later runs only
  add keys it lacks and never change existing values. After editing it, apply the change with
  `docker compose -f compose.yaml -f compose.stack.yaml up -d` in `ui/control-plane/`.
- **Secrets:** Passwords and keys are saved in gitignored `.env` files. Never commit `.env` files.
- **Timing and errors:** The first run can take over an hour. The script stops at the first error and prints the
  reason. Increase `WAIT_SECS` if model downloads need more time.
- **Engine that keeps failing:** an engine that runs out of memory or crashes is restarted by
  Docker. The script stops after 3 such restarts, or at once when Docker reports the engine was
  killed for lack of memory, and names the container to check with `docker logs`. Change the limit
  with `MAX_RESTARTS=<n> ./installation.sh`.
- **Re-runs:** Running `./installation.sh` again reuses your settings with no prompts. Run
  `./installation.sh --models` to change models.
- **Network security:** LiteLLM (port `4000`) and model ports listen on all interfaces, and model ports have no
  authentication. Block them with a firewall on shared networks. All other services listen on `127.0.0.1` only.

## Reinstalling on the Same Host

Use a fresh host if you can. If another copy of this repository is already installed on the host, this
copy reuses its containers and data, including the database.

The database keeps the passwords from the first install, stored in that copy's
`enterprise-agent-toolkit/docker/vault.yml`. If this copy has different passwords, the script stops with one of
these errors:

- `vault.yml is missing, and a new one would not match agentic-postgres's passwords`
- `agentic-postgres refuses the vault.yml password of <roles>`

To fix it, choose one:

- **Keep the data:** copy `enterprise-agent-toolkit/docker/vault.yml` from the other copy into this one, then run
  the script again.
- **Start fresh:** run `./installation.sh --uninstall` (this **deletes the databases**), then run the script again.

If `mcp-servers-video-curation-search-schema-1` exits with code 4 instead of 0, the search index format has changed.
Recreate the index database, then run the script again. **This deletes the search index:**

```bash
docker exec agentic-postgres psql -U postgres -c 'DROP DATABASE agentdb WITH (FORCE)' \
  -c 'CREATE DATABASE agentdb OWNER agentuser' -c 'REVOKE CONNECT ON DATABASE agentdb FROM PUBLIC'
```

## Uninstall

```bash
./installation.sh --uninstall
# append --purge to also delete downloaded models and caches
# append --yes to skip confirmation
```

The uninstaller matches Docker items by name, so it works from any copy of the repository.

### What is removed

- **Containers:** `agentic-*` (LiteLLM, vLLM, Florence-2, Postgres, Redis), `mcp-servers-*`, and `imf-*` (Control
  Plane, Demo UI, Langflow, pgAdmin), plus their anonymous volumes.
- **Networks:** `docker_agentic-net`, `docker_db-net`, `docker_db-host`, `docker_model-net` and `mcp-servers_mcp-net`.
- **Data volumes (cannot be recovered):**
  - Databases and search index: `docker_postgres-data`, `docker_redis-data`, `mcp-servers_pgvector-data`
  - App data: `imf-langflow_langflow-data`, `imf-pgadmin_pgadmin-data`
  - Unused toolkit volumes: `docker_flowise-data`, `docker_clickhouse-data`, `docker_minio-data`
- **Model caches (only with `--purge`):** `docker_vllm-model-cache-*`, `docker_vllm-models`,
  `docker_florence2-model-cache`, and the host model folder (`$IMF_HF_CACHE`, default `~/.cache/imf-models`). Without
  `--purge`, models are kept so reinstalls skip downloading them.

### What is kept

- **Container images:** Run `docker image prune -a` to delete unused images.
- **Config files:** `enterprise-agent-toolkit/` (`docker/vault.yml`, `docker/config.cfg`, `docker/.env`),
  `mcp-servers/.env`, `ui/control-plane/.env`, `ui/demo/.env`, and `mcp-servers/media-processing/.models`. A later run
  reuses these files and passwords without prompts. Delete them to start fresh with all prompts.
