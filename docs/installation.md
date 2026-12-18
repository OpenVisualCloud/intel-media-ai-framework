# Media AI Framework: Installation

[← Back to Getting Started](getting-started.md#31-installation)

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
git clone https://github.com/OpenVisualCloud/intel-media-ai-framework.git
cd intel-media-ai-framework
git checkout <tag>    # the release to install, from the repository's Releases page

# List installation options
./installation.sh --help

# Run the installation script with default options
./installation.sh
```

| Setting | Purpose |
| :--- | :--- |
| `--models` | Opens the model menu again to change models after the initial setup, and asks again whether to install the Ultralytics YOLO models. |
| `IMF_MODELS=<model>,<model>` | Selects models directly and skips the menu for those categories. |
| `IMF_CPUS=<cpulist>` | Pins model engines to specific CPUs. Use `auto` for vLLM defaults, or `IMF_CPUS=` to clear. You may refer to [Hardware Optimization](hardware_optimization.md) for guidance on CPU selection. |
| `IMF_DETERMINISTIC=1` | Sets chat, vision, and Whisper temperature to `0` for repeatable results. Required for [benchmarks](../tests/docs/benchmarks.md). Use `0` to turn off. |
| `IMF_CALL_LOG=1` | Logs one JSON line per upstream call (`CURATION_CALL_LOG=1` in `mcp-servers/.env`). Required for [benchmarks](../tests/docs/benchmarks.md). Use `0` to turn off. |
| `IMF_YOLO=1` | Installs the Ultralytics YOLO models for object detection and tracking without asking. By setting it you accept their AGPL-3.0 license, see [Object Detection Models (AGPL-3.0)](#object-detection-models-agpl-30). Use `0` to not install them. The answer is saved for later runs. |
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
IMF_DETERMINISTIC=1 IMF_CALL_LOG=1 IMF_YOLO=1 ./installation.sh

# Add the object detection models (AGPL-3.0) to an existing setup
IMF_YOLO=1 ./installation.sh

# Wait up to 3 hours for model downloads
WAIT_SECS=10800 ./installation.sh
```

> **Video Walkthroughs**: We have also provided video walkthroughs to guide you through the installation and setup process.
>
> For full installation,
> download the [Full Installation Walkthrough here](video-guide.md#1-fresh-install).
>
> For installation with `--models`, download the [Installation Choosing Models Walkthrough here](video-guide.md#2-choosing-models).
>
> For full installation with `IMF_CPUS=auto`, download the [Automatic CPU Placement Walkthrough here](video-guide.md#3-automatic-cpu-placement).

## Step-by-step guide

1. **Set proxy:** Enter your proxy URL if needed. Your shell proxy settings are used by default.

   ![Corporate Proxy Setup Prompt](images/installation-1.png)

2. **Dependency Installation Prompt:** The installer needs Ubuntu with `sudo`. If `git`, `curl`, `make`, `python3`,
   `openssl` or Docker Engine is missing, it offers to install them (Docker from Docker's official apt repository),
   asking for your `sudo` password, and continues on its own. Log out and back in before running `docker` yourself.
   Docker from the snap store is not supported: its confinement keeps it from the model caches and the proxy
   settings, so the installer stops and asks you to use Docker Engine instead. With rootless Docker, the proxy is set
   for your own Docker service (`systemctl --user`), without `sudo`.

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
    > **47 GB free disk space**: the model weights in `~/.cache/imf-models` (`IMF_HF_CACHE`), the images in the Docker
    > data directory. The script checks memory and each disk, and prompts a warning if space is low.

   ![Interactive Model Selection Menu](images/installation-7.png)

6. **Choose the object detection models:** The installer asks whether to install the Ultralytics YOLO models
   (AGPL-3.0). Read [Object Detection Models (AGPL-3.0)](#object-detection-models-agpl-30) before you answer. The
   default is **No**. Without these models, object detection and tracking are unavailable. Without a terminal, the
   installer does not ask: it uses `IMF_YOLO`, else the answer an earlier run saved, else **No**.

7. **Model downloading:** Model download status and resource check. Before downloading, the installer stops if a
   port it publishes on `127.0.0.1` is taken and names what holds it.

   ![Model Download status and Resource Check](images/installation-8.png)

8. **Wait for setup:** Wait for images and models to download and start. The first run **can take over an hour depending
    on your network speed**.

    Run this in a **new separate terminal session** to check the status of the container builds (all containers should
    give `Up` and `healthy` status). The screenshot below shows the expected list of running containers. The presence of
    `agentic-vllm-<model>` and `agentic-florence2-base` containers depends on which models you have selected during the
    earlier model selection step.

    ```bash
    docker ps --format 'table {{.Names}}\t{{.Status}}'
    ```

    ![Docker ps Container Verification](images/installation-10.png)

   When the setup is complete, you should see a summary of the installed components and the endpoints,
   and their corresponding credentials saved in different `.env` files.

   The default username is `admin` for Control plane, Demo UI, LiteLLM, and Langflow, except pgAdmin, which uses
   `admin@example.com`. You may refer to the table below for the corresponding credential variables and `.env` files.

   | Application | Credential variable | File (relative to repo root) |
   | :--- | :--- | :--- |
   | Control plane | `IMF_CP_PASSWORD` | `ui/control-plane/.env` |
   | Demo UI | `IMF_DEMO_PASSWORD` | `ui/demo/.env` |
   | LiteLLM | `LITELLM_MASTER_KEY` | `enterprise-agent-toolkit/docker/.env` |
   | Langflow | `LANGFLOW_SUPERUSER_PASSWORD` | `ui/langflow/.env` |
   | pgAdmin | `PGADMIN_PASSWORD` | `ui/pgadmin/.env` |

   To print a password, run its command from the repo root:

   ```bash
   grep '^IMF_CP_PASSWORD=' ui/control-plane/.env                    # Control plane
   grep '^IMF_DEMO_PASSWORD=' ui/demo/.env                           # Demo UI
   grep '^LITELLM_MASTER_KEY=' enterprise-agent-toolkit/docker/.env  # LiteLLM
   grep '^LANGFLOW_SUPERUSER_PASSWORD=' ui/langflow/.env             # Langflow
   grep '^PGADMIN_PASSWORD=' ui/pgadmin/.env                         # pgAdmin
   ```

   ![Installation Summary and Completed Endpoints](images/installation-9.png)

   > **Note:** If setup stops at step 8/13 (Wait for models) because a model fails to start after 3 retries, check
   > the free memory on NUMA node 0 with `numactl --hardware`. If `node 0 free` is below what the selected models
   > need, NUMA node 0 does not have enough local memory for the model servers, even if total system memory is
   > enough. This can happen on dual-socket systems where each socket has its own memory.
   >
   > Workaround: if your system has Sub-NUMA Clustering (SNC) enabled in BIOS, disable it, or add `numa=off` to the
   > kernel command line (for example, add it to `GRUB_CMDLINE_LINUX` in `/etc/default/grub`, run
   > `sudo update-grub`, and reboot). Then run the installer again.
   >
   > Tradeoff: with NUMA turned off, the kernel treats all memory as one pool, so processes often read memory from
   > the other socket. This adds memory latency and lowers inference throughput. Use this only to get the stack
   > running, and remove `numa=off` when node 0 has enough free memory.

## Object Detection Models (AGPL-3.0)

Object detection and tracking use two Ultralytics YOLO models, `yolo26s` (profile `coco-detection-v1`) and
`yolo26s-pose` (profile `person-pose-v1`). Ultralytics licenses them under the
[GNU Affero General Public License v3.0 (AGPL-3.0)](https://ultralytics.com/license), not under this project's
Apache-2.0 license. The AGPL-3.0 sets conditions on distributing the models and on offering them to others over a
network. Check that these terms work for you before you install them. Their rights review is pending, so use them
for internal evaluation only. The details are in
[mcp-servers/media-processing/THIRD-PARTY-PROGRAMS](../mcp-servers/media-processing/THIRD-PARTY-PROGRAMS).

For that reason the installer does not install them unless you agree. If you answer **Yes** (or set `IMF_YOLO=1`),
it downloads and converts them together with the other media-processing models, and saves your answer for later runs.

Without them, the rest of the stack works, but these features are unavailable:

- The `detect_objects` and `track_objects` tools of the media-processing MCP server.
- Object detection in curation. The `frames-full` and `full` plans still run, but caption whole frames, without
  the objects in them and their captions, so a search for an object finds only what the frame captions mention.
  `start_curation` and the job's warnings say so.
- The benchmarks in `tests/scenarios/bench/`, which run the `full` plan with object detection.

Curation, search, the Demo UI and the Control Plane work without them.

The installer asks the question once, on the first install and on the first run after an upgrade from a version that
did not ask, and keeps the answer in `enterprise-agent-toolkit/docker/config.cfg` (`imf_yolo=`). Without a terminal it
does not ask: it uses `IMF_YOLO` when set, else the kept answer, else **No**.

To add them later, run `IMF_YOLO=1 ./installation.sh`, or `./installation.sh --models` and answer **Yes**. The
installer restarts media-processing so that it loads them, and warns if it did not. Answering **No** later does not
remove models that an earlier run installed: the installer warns that they are still in use, and prints the command
that removes them.

## Open the UIs

Verify by opening these links on the web browser and the installation steps are complete. From a remote computer,
forward the ports over SSH first:

```bash
ssh -L 8080:localhost:8080 -L 5173:localhost:5173 -L 7860:localhost:7860 -L 4000:localhost:4000 -L 5050:localhost:5050 <username>@<remote-server-ip>
```

- **Control Plane:** <http://127.0.0.1:8080>
- **Demo UI:** <http://127.0.0.1:5173>
- **Langflow:** <http://127.0.0.1:7860>
- **LiteLLM:** <http://127.0.0.1:4000/ui>
- **pgAdmin:** <http://127.0.0.1:5050>

> **Video Walkthroughs:** We have also provided video walkthroughs to guide you through opening the UIs.
> Download the [Opening the UIs Walkthrough here](video-guide.md#4-opening-the-uis).

Control Plane Dashboard:
![Control Plane Dashboard](images/installation-11.png)

Langflow UI:
![Langflow UI Main Page](images/installation-12.png)

Langflow UI Graph Composer:
![Langflow UI Graph Composer](images/langflow-understanding-the-graph-1.png)

Demo UI:

![Demo UI](images/demo-opening-the-application.png)

## Upgrading an Existing Install

To upgrade, check out the newer release in the same repository checkout and run `./installation.sh` again. It keeps
your answers, passwords, databases and downloaded models, and asks only what is new.

- **The toolkit checkout moves with it.** `enterprise-agent-toolkit/` is moved to the toolkit commit the new release
  pins; your `docker/config.cfg`, `vault.yml` and `.env` stay. The script stops if that checkout was changed by hand,
  and says how to fix it.
- **Network:** besides the hosts of the first install, the script now needs `ghcr.io` and
  `pkg-containers.githubusercontent.com`, where the LiteLLM image comes from.
- **Disk:** the new images (vLLM, LiteLLM, PostgreSQL) take about 11 GB more. The old images stay until you remove
  them with `docker image prune -a`.
- **LiteLLM upgrades its database on first start, and this cannot be undone.** See going back, below.
- **Installs made before 2026-12-08** also move PostgreSQL to a newer Debian base. If `docker logs agentic-postgres`
  or pgAdmin then warns that a database `has a collation version mismatch`, rebuild the indexes once:

  ```bash
  for db in $(docker exec agentic-postgres psql -U postgres -Atc "SELECT datname FROM pg_database WHERE datallowconn"); do
    docker exec agentic-postgres psql -U postgres -d "$db" -c "REINDEX DATABASE \"$db\"" \
      -c "ALTER DATABASE \"$db\" REFRESH COLLATION VERSION"
  done
  ```

**Going back to an earlier release** is a fresh install of that release:

1. Run `./installation.sh --uninstall`. This **deletes the databases, including the search index**, so videos must be
   curated again; the models stay.
2. Check out the earlier release, then put the toolkit at the commit it pins (`TK_REF` in its `installation.sh`),
   keeping your saved answers:

   ```bash
   cp -p enterprise-agent-toolkit/docker/config.cfg /tmp/imf-config.cfg
   git -C enterprise-agent-toolkit checkout -f <TK_REF of that release>
   cp -p /tmp/imf-config.cfg enterprise-agent-toolkit/docker/config.cfg
   ```

3. Run `./installation.sh`.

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

> **Video Walkthroughs:** We have also provided video walkthroughs to guide you through uninstalling and purging the stack.
> Download the [Uninstall and Purge Walkthrough here](video-guide.md#9-uninstall-and-purge).

### What is removed

- **Containers:** `agentic-*` (LiteLLM, vLLM, Florence-2, Postgres, Redis), `mcp-servers-*`, and `imf-*` (Control
  Plane, Demo UI, Langflow, pgAdmin), plus their anonymous volumes.
- **Networks:** `docker_agentic-net`, `docker_db-net`, `docker_db-host`, `docker_model-net` and `mcp-servers_mcp-net`.
- **Data volumes (cannot be recovered):**
  - Databases and search index: `docker_postgres-data`, `docker_redis-data`, and `mcp-servers_pgvector-data` if an
    earlier version left one behind
  - App data: `imf-langflow_langflow-data`, `imf-pgadmin_pgadmin-data`
  - Unused toolkit volumes: `docker_flowise-data`, `docker_clickhouse-data`, `docker_minio-data`
- **Model caches (only with `--purge`):** `docker_vllm-model-cache-*`, `docker_vllm-models`,
  `docker_florence2-model-cache`, and the host model folder (`$IMF_HF_CACHE`, default `~/.cache/imf-models`). Without
  `--purge`, models are kept so reinstalls skip downloading them.
- **Settings and secrets (only with `--purge`, after a second y/N prompt; `--purge --yes` deletes them):**
  `enterprise-agent-toolkit/docker/vault.yml`, `docker/config.cfg` (Hugging Face token, proxy, no_proxy),
  `docker/.env`, `mcp-servers/.env`, and `ui/{control-plane,demo,langflow,pgadmin}/.env`. The next install asks every
  question again and makes new passwords.
- **Docker client proxy (only with `--purge`, after its own y/N prompt; `--purge --yes` removes it):** the
  `proxies.default` entry in `~/.docker/config.json`. The rest of the file, such as registry logins, stays.

### What is kept

- **Container images:** Run `docker image prune -a` to delete unused images.
- **Settings and secrets**, unless `--purge` deleted them (see above). A later run reuses them without prompts.
- **Other files:** the `enterprise-agent-toolkit/` checkout, `mcp-servers/media-processing/.models` (with the
  Ultralytics YOLO models, if installed), and the Docker
  daemon proxy drop-in (`/etc/systemd/system/docker.service.d/imf-proxy.{conf,env}`).

## Expected results and notes

For healthy container states, sign-in, secrets, re-runs and
network security notes, see [Expected Results and Notes](expected-results-and-notes.md).

[← Back to Getting Started](getting-started.md#31-installation)
