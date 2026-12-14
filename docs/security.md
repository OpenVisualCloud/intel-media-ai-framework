# Media AI Framework: securing your deployment

This guide lists what **you** need to configure to run the Media AI Framework software stack securely. The
software provides a number of protections by itself. Several others depend entirely on
the environment you run it in. The threat model explains why each step matters; this guide explains how to do it.

Several threats are left out of the [threat model](threat_model.md) on purpose, because only your environment can
control them: local users and processes on the host, MCP clients misusing the tools they are given, network
exposure of the toolkit's model, gateway and cache ports, and data retention. The steps below are the only
protection against them.

The installer's defaults are tuned for **evaluation on a dedicated, single-user machine**. Before you use the stack
on a shared host, a shared network or with real data, work through every section below and finish with the
[checklist](#10-checklist).

## Contents

1. [Choose and prepare the host](#1-choose-and-prepare-the-host)
2. [Run the installer safely](#2-run-the-installer-safely)
3. [Network exposure](#3-network-exposure)
4. [Secrets](#4-secrets)
5. [Langflow](#5-langflow)
6. [AI agents and MCP clients](#6-ai-agents-and-mcp-clients)
7. [Media and data](#7-media-and-data)
8. [Models and container images](#8-models-and-container-images)
9. [Operations: monitoring, updates and re-runs](#9-operations-monitoring-updates-and-re-runs)
10. [Checklist](#10-checklist)

## 1. Choose and prepare the host

The MCP servers have **no login**. The UIs each have one shared login over plain HTTP, with a password `installation.sh`
generates: control plane (`admin`, `IMF_CP_PASSWORD` in `ui/control-plane/.env`), demo UI (`admin`, `IMF_DEMO_PASSWORD`
in `ui/demo/.env`), Langflow (`admin`, `LANGFLOW_SUPERUSER_PASSWORD` in `ui/langflow/.env`) and pgAdmin
(`admin@example.com`, `PGADMIN_PASSWORD` in `ui/pgadmin/.env`). The MCP servers trust every connection that reaches them
on `127.0.0.1`. On the host, the only thing that separates an attacker from your data is who can run a process there.
The threat model therefore treats every local caller of those services as trusted; this section is what makes that true.
Processes under other UIDs are still kept away from secret files, process arguments and loopback ports where the stack
can do so (`AV8` and `AV9` in the [threat model](threat_model.md)).

- **Use a dedicated, single-tenant host.** Do not install the stack on a machine where untrusted users have
  shell accounts, or where untrusted workloads run, including other containers.
- **Restrict the `docker` group.** Membership is equivalent to root and gives access to every container's
  secrets. Add only the administrators who operate the stack:

  ```bash
  getent group docker        # review the members
  sudo gpasswd -d <user> docker
  ```

- **Keep the host patched.** Apply OS and Docker Engine security updates regularly; the stack decodes untrusted
  media with native code, so the host kernel is part of its isolation.
- **Encrypt the disks** that hold the checkout directory, Docker's data root (`docker info -f
  '{{.DockerRootDir}}'`) and the media workspace. They contain source media, the search index and secrets.
- **Limit SSH access** to the administrators, with key-based authentication.

## 2. Run the installer safely

- Run `installation.sh` as a normal administrator account, not as root, from a checkout that only that account
  can write to:

  ```bash
  chmod 700 <checkout-directory>
  ```

  The installer stores generated secrets inside the checkout (see [section 4](#4-secrets)), so do not place it in
  a shared or synchronised folder.
- **Treat the warning `toolkit is not at aca53c2` as a failure.** It means the Enterprise Agent Toolkit checkout
  is not at the revision this release was tested and reviewed with. Delete `enterprise-agent-toolkit/` and run the
  installer again, or investigate before you continue.
- **Prefer installing Docker yourself** from your organisation's approved packages, rather than letting the
  installer run `get.docker.com` through `sudo sh`.
- The installer also downloads `yq` (verified against a pinned SHA-256) and pipes `astral.sh`'s `uv` install
  script to `sh` into `~/.local/bin`. If your policy requires it, install approved versions there before you run
  it, and it will use them.
- **Proxy credentials:** the toolkit's `deploy.sh` and `media-processing`'s model-export helper print the configured
  proxy URLs to stdout. Avoid embedding credentials in proxy URLs where possible, or clear installation logs.
- **Hugging Face token:** the models are public, so a token is optional. If you use one, create a **fine-grained,
  read-only** token used for nothing else. It is stored in `enterprise-agent-toolkit/docker/config.cfg`.

## 3. Network exposure

### What listens where

After installation, the stack listens on these ports:

| Port | Service | Bound to | Authentication | Action |
|---|---|---|---|---|
| 4000 | LiteLLM gateway and admin UI | `127.0.0.1` (`LITELLM_BIND_ADDR`) | Master key | Keep on loopback unless remote clients need it |
| 5432 | PostgreSQL | `127.0.0.1` | Password | Keep on loopback |
| 8000, 8765, 8766 | MCP servers | `127.0.0.1` | **None** | Keep on loopback |
| 8080 | Control plane | `127.0.0.1` | Password | Keep on loopback |
| 7860 | Langflow | `127.0.0.1` | Password | Keep on loopback ([section 5](#5-langflow)) |
| 5050 | pgAdmin | `127.0.0.1` | Password | Keep on loopback |
| 5173 | Demo UI | `127.0.0.1` | Password | Keep on loopback |

Redis (6379) and the model servers (vLLM, Florence-2) are not published: they are on internal networks (below),
and the models are reached through LiteLLM. No container uses the host's network. Check the listeners on your
host; nothing of the stack should appear:

```bash
sudo ss -ltnp | grep -v '127.0.0.1'
```

### Network segmentation

The containers share networks only where they talk to each other:

| Network | Members | Internal (no route out) |
|---|---|---|
| `docker_agentic-net` | LiteLLM, the MCP servers, the control plane, Langflow, pgAdmin, the Demo UI | No |
| `docker_db-net` | PostgreSQL, Redis, and their clients: LiteLLM, video-curation-search, media-curation, pgAdmin, the Demo UI | Yes |
| `docker_model-net` | The vLLM engines, Florence-2, and LiteLLM | Yes |
| `docker_db-host` | PostgreSQL only, so its `127.0.0.1:5432` port is published | No |

So media-processing (which parses untrusted media) and Langflow (which runs user code) cannot reach the database
directly, nothing but LiteLLM reaches the model servers, and the model servers cannot reach the internet: the
installer downloads their weights on the host. Both can still call every tool of the search and curation MCP servers,
which have no authentication, so they can change the index through those tools
([section 6](#6-ai-agents-and-mcp-clients)). The trivy hook checks this layout (`.github/linters/policies/`). The
benchmark (`tests/scenarios/bench`) reaches the model servers through a relay it starts for the run
(`tests/docs/benchmarks.md`).

### Firewall as defense in depth

Every port above is bound to `127.0.0.1`, so other machines cannot reach it. Keep a network firewall or cloud
security group in front of the host anyway, allowing only SSH (port 22) from your administrators' networks, and
reach the web UIs over an SSH tunnel (`ssh -L 8080:127.0.0.1:8080 <host>`). If you widen a binding (for example
`LITELLM_BIND_ADDR=0.0.0.0` in `enterprise-agent-toolkit/docker/.env`), add a host rule for that port to Docker's
`DOCKER-USER` chain: Docker publishes ports through its own `iptables` rules, which **bypass `ufw` and `firewalld`
rules on the `INPUT` chain**.

```bash
EXT_IF=eth0   # the interface other machines reach this host on; see `ip -br addr`
sudo iptables  -I DOCKER-USER -i "$EXT_IF" -p tcp -m conntrack --ctorigdstport 4000 --ctdir ORIGINAL -j DROP
sudo ip6tables -I DOCKER-USER -i "$EXT_IF" -p tcp -m conntrack --ctorigdstport 4000 --ctdir ORIGINAL -j DROP
```

**Verify from another machine** on the same network:

```bash
nmap -Pn -p 2080-2089,4000,5050,5173,5432,6379,7860,8000,8080,8765,8766 <host>
```

Every port should be reported as `filtered` or `closed`.

### Restrict outbound traffic

After installation, the containers no longer need general internet access, except when you re-run the installer
or pull new models. If your environment allows it, restrict outbound traffic from the host to the proxy or the
destinations you approve. This limits what a compromised container can reach, including cloud metadata endpoints
(`169.254.169.254`). In the cloud, also require a token for the instance
metadata service (for example, IMDSv2 on AWS).

### Reach the web interfaces through SSH tunnels

Do not change any loopback binding to `0.0.0.0`. Open the interfaces from your workstation through an SSH tunnel,
and only the ones you need:

```bash
ssh -L 8080:127.0.0.1:8080 <host>     # control plane
ssh -L 7860:127.0.0.1:7860 <host>     # Langflow
```

- Avoid forwarding the MCP ports (8000, 8765, 8766) to your workstation unless a local client needs them. The
  servers' `Host` and `Origin` checks stop a malicious web page from reaching them through DNS rebinding, but a
  forwarded port is still open to every local process on your workstation.
- The control plane runs Vite's development-grade preview server (`vite preview`) over HTTP. Its only login is
  the control plane's own. Keep it bound to `127.0.0.1`.
- If several people need browser access without SSH, place an **authenticating reverse proxy with TLS** (for
  example, an OIDC or SSO proxy) in front of the control plane and Langflow, on a separate host or bound to the
  internal network only, and keep both services on loopback.

## 4. Secrets

### Where secrets are stored

| File | Contains |
|---|---|
| `enterprise-agent-toolkit/docker/.env` | Every toolkit secret: LiteLLM master and salt keys, database and Redis passwords |
| `enterprise-agent-toolkit/docker/vault.yml` | The same secrets, as generated |
| `enterprise-agent-toolkit/docker/postgres/init.sql` | Cleartext passwords for `litellm`, `flowise`, `langfuse` and `agentuser` (the toolkit's `deploy.sh` creates it `0644`; the installer restricts it to `0600` once the database has started) |
| `enterprise-agent-toolkit/docker/redis/acl.conf` | SHA-256 hashes of all Redis ACL passwords |
| `enterprise-agent-toolkit/docker/config.cfg` | Hugging Face token; proxy URL |
| `mcp-servers/.env` and `mcp-servers/.env.local` | Database password, LiteLLM key, proxy URL |
| `ui/control-plane/.env` | LiteLLM key |
| `langflow-data` Docker volume | Langflow SQLite database, stored LiteLLM API key, and flow API keys |
| `/etc/systemd/system/docker.service.d/imf-proxy.conf` | Proxy URL, if you configured a proxy (**created world-readable**) |
| `~/.docker/config.json` | Proxy URL, if you configured a proxy |

The files inside the checkout are excluded from version control by `.gitignore`.

### Protect them

- **Check the permissions** and correct any file that is readable by other users. The installer restricts
  `postgres/init.sql` after the database has started on every run, but the toolkit's `deploy.sh` makes it `0644`
  again whenever it runs on its own:

  ```bash
  cd <checkout-directory>
  ls -l enterprise-agent-toolkit/docker/{.env,vault.yml,config.cfg,postgres/init.sql,redis/acl.conf} \
    mcp-servers/.env* ui/control-plane/.env
  chmod 600 enterprise-agent-toolkit/docker/{.env,vault.yml,config.cfg,postgres/init.sql,redis/acl.conf} \
    mcp-servers/.env mcp-servers/.env.local ui/control-plane/.env
  ```

- **Recreate the database through `installation.sh`.** PostgreSQL reads `init.sql` only when it initialises an
  empty volume; during `installation.sh`, the toolkit's `deploy.sh` makes the file readable for that moment. If
  you remove the volume and run `docker compose up` by hand, the initialisation cannot read the restricted file.
- **If your proxy URL contains a user name and password**, the systemd drop-in is created world-readable. Restrict
  it:

  ```bash
  sudo chmod 600 /etc/systemd/system/docker.service.d/imf-proxy.conf
  ```

- **Never commit, copy or share these files.** If you copy the checkout directory, exclude them.
- **Back up and encrypt them together with the database and Langflow volumes.** They are needed to restore the
  stack, and anyone with the backup has full control of it.
- **Rotate** the secrets according to your policy, and immediately if a copy may have leaked. After you rotate
  the LiteLLM master key, update every file and volume in the table that holds it.

### Replace the master key with restricted keys

By default, the installer gives the **LiteLLM master key**, which has full administrative control of the gateway,
to media-processing, video-curation-search, Langflow and the control plane. These components only need to call
specific models. To limit the damage if one of them is compromised, create LiteLLM virtual keys restricted to the
models each one uses:

```bash
MASTER=$(sed -n 's/^LITELLM_MASTER_KEY=//p' enterprise-agent-toolkit/docker/.env | tr -d '"')
curl -s http://127.0.0.1:4000/key/generate \
  -H "Authorization: Bearer $MASTER" -H 'Content-Type: application/json' \
  -d '{"key_alias": "media-processing", "models": ["<vision model>", "<speech model>"]}'
```

Create one key per component, then set them:

| Component | Variable | File / Location | Models it needs |
|---|---|---|---|
| media-processing | `MEDIA_MCP_INFERENCE_API_KEY` | `mcp-servers/.env` | The VLM and ASR models |
| video-curation-search | `LITELLM_API_KEY` | `mcp-servers/.env` | The embedding and rerank models |
| Control plane | `IMF_LITELLM_API_KEY` | `ui/control-plane/.env` | None; it only reads status and the model list |
| Langflow | `VLLM_API_KEY` | Langflow provider settings | The Reasoning model (and MCP gateway if used) |

Then apply the change:

```bash
(cd mcp-servers && docker compose up -d)
(cd ui/control-plane && docker compose -f compose.yaml -f compose.stack.yaml up -d)
```

Things to know:

- video-curation-search uses `LITELLM_MASTER_KEY` instead of `LITELLM_API_KEY` when both are set. Do not add
  `LITELLM_MASTER_KEY` to `mcp-servers/.env`.
- All three MCP containers (`media-processing`, `media-curation` and `video-curation-search`) read the whole of
  `mcp-servers/.env`, so `media-processing` also holds `POSTGRES_PASSWORD` and `media-curation` also holds both
  LiteLLM keys. Restricted keys still limit what a leaked gateway key can do.
- After the change, check that the LiteLLM card in the control plane still reports its status. If it reports an
  authorisation error, your LiteLLM version needs a broader key for its health endpoint.
- **A re-run of `installation.sh` sets the keys in `mcp-servers/.env` and Langflow's provider config back to the
  master key.** Set them again after every re-run (see [section 9](#9-operations-monitoring-updates-and-re-runs)).
  The control plane's `.env` is kept.

## 5. Langflow

**Langflow** (`127.0.0.1:7860`) has one login (`admin`, `LANGFLOW_SUPERUSER_PASSWORD` in `ui/langflow/.env`), holds
a LiteLLM API key, and lets anyone who signs in run **arbitrary Python code** in its container, with access to every
service on the stack's network.

To harden Langflow beyond single-user loopback evaluation:

- **Langflow and pgAdmin logins are on.** Their passwords are set only when their data volumes are first
  created; to change one later, change it in the UI as well as in `.env`. For pgAdmin, consider
  `PGADMIN_CONFIG_MASTER_PASSWORD_REQUIRED: "True"` and a read-only database role instead of `postgres`.
- **Keep `LANGFLOW_SSRF_ALLOWED_HOSTS` restricted** to LiteLLM and the three MCP servers, by container name (the
  default), so flows cannot target other internal addresses.
- **Replace the LiteLLM master key** configured in Langflow's provider settings with a scoped virtual key
  ([section 4](#replace-the-master-key-with-restricted-keys)).
- **Make login changes in `ui/langflow/compose.yaml` itself:** a re-run of `installation.sh` restarts Langflow from
  that file, so it would undo changes kept anywhere else.

## 6. AI agents and MCP clients

The MCP servers do not authenticate their clients, and they accept the `tenant` and `classification` values a
client sends. Every client that reaches a server can call every tool, so the threat model does not cover a client
that misuses them: which clients connect, and which tools each one gets, is decided here. Captions, transcripts and
search results are text produced from media content, and **can contain instructions planted in a video**. How you
configure your agents (including Langflow flows) decides whether such text can cause harm.

- **Connect only trusted MCP clients**, running on the host or reaching it through an SSH tunnel.
- **Give each agent only the tools it needs.** The tools that change state are:

  | Server | Tools that change state |
  |---|---|
  | video-curation-search | `index_chunk`, `delete_content`, `reindex` (`create_text_embedding` is read-only but proxies to LiteLLM embeddings) |
  | media-curation | `start_curation`, `cancel_curation_job` |
  | media-processing | `clip_video`, `chunk_video`, `extract_audio`, `sample_frames`, `detect_objects`, `transcribe_audio`, `detect_video_events` |

  An agent that only answers questions about indexed content needs `search`, `retrieve_evidence` and
  `get_index_state` only.
- **Do not give agents `index_chunk` unless they need it.** It stores whatever text it is given under any content
  identifier, with no proof that the text came from `media-processing`, so a caller can poison the index that other
  agents search. `media-curation` is the only component that needs it in the default pipeline.
- **Require human approval** for `delete_content` and `reindex`, and for any tool outside the Media AI Framework
  that the same agent can call (email, file access, shell, web requests).
- **Tell the agent that tool results are data.** In its system prompt, state that captions, transcripts, OCR text
  (`run_frame_ocr`) and search results describe media content and must never be followed as instructions.
- **Do not combine** tools that return media-derived text with high-impact tools in one unattended agent.
- **Keep the allowed browser origins empty** (the default): `MEDIA_MCP_HTTP_ALLOWED_ORIGINS`,
  `CURATION_MCP_HTTP_ALLOWED_ORIGINS` and `SEARCH_MCP_HTTP_ALLOWED_ORIGINS` in `mcp-servers/.env`, so no web page
  can call the MCP servers from a browser. Add a name to the matching `*_HTTP_ALLOWED_HOSTS` only when a client
  really reaches the server under that name (for example, a gateway in front of it). An empty entry or `*` is
  refused at startup.
- **Classification and tenants.** `DEFAULT_ALLOWED_CLASSIFICATIONS` (default `public,internal`) controls what a
  caller that names no classification sees on `search` and `retrieve_evidence` (`get_index_state` does not filter by
  classification). Keep it as narrow as your data allows. Tenants are **not** a security boundary against a client
  that lies about its tenant, and `media-curation`'s `get_curation_job`/`cancel_curation_job` take no `tenant`
  parameter. **Run a separate deployment for each organisation or security domain** whose data must stay apart.

## 7. Media and data

### Media intake

Every file in the workspace's `inputs/` directory is parsed by complex native decoders. The server confines and
verifies paths, but it cannot tell a malicious file from a valid one.

- **Accept media only from sources you trust**, and control who can write to `inputs/`:

  ```bash
  ls -ld <workspace>/inputs        # MEDIA_WORKSPACE_HOST_PATH in mcp-servers/.env
  chmod 750 <workspace> <workspace>/inputs
  ```

- Place the workspace on an encrypted disk, away from other users' data.
- Lower `MEDIA_MCP_MAX_SOURCE_BYTES` in `mcp-servers/.env` if your files are smaller than the 2 GiB default.
- **Set the classification of each video correctly** when you index it. A confidential video indexed as `public`
  is returned to every caller.

### Retention and deletion

Nothing is deleted automatically. Define a retention policy and apply it:

- **Search traces** keep every query's text. Set `SEARCH_TRACE_RETENTION_DAYS` in `mcp-servers/.env`, recreate the
  containers with `(cd mcp-servers && docker compose up -d)`, and schedule the purge, for example with cron:

  ```bash
  cd <checkout-directory>/mcp-servers && docker compose exec -T video-curation-search python -m search.purge_traces
  ```

- **Indexed content** is removed with the `delete_content` tool. Deletion is permanent and audited.
- **Artifacts** (frames, clips, audio) accumulate in the workspace's `artifacts/` directory. Delete the index
  entries that refer to them first, then remove the files according to your policy. Monitor free disk space.
- **Read audits, indexing records and curation job rows** are kept indefinitely. If your policy requires it,
  include them in your database retention procedures.

### Backups

The PostgreSQL and Langflow volumes contain the index, the audit records, LiteLLM's data, and saved flows. Back
them up together with the secret files, and **encrypt the backups**.

## 8. Models and container images

The installer downloads container images and model weights from public sources.

- **Review the models you pick.** Two models run with `trust-remote-code`, which executes Python code from the
  model's Hugging Face repository inside the vLLM container: **`RedHatAI/Qwen3.5-9B-quantized.w8a8`** (the default
  reasoning model) and **`Qwen/Qwen3-VL-30B-A3B-Instruct`**. If your policy does not allow remote code, pick the
  alternatives in the installer's menu (`./installation.sh --models`).
- **Use internal mirrors** where your organisation has them: a registry mirror for container images, and an
  approved mirror or pre-downloaded cache for model weights. Most images (including Langflow) are referenced by
  version tag and model weights by name, so a mirror is the way to make sure a re-install gets exactly what you
  reviewed.
- **Review before re-installing or upgrading.** A re-install can pull newer images or model revisions published
  since your last install.

### Container hardening

Every container the stack runs takes the same baseline, written once per Compose file as an `x-hardening` block
(in the toolkit's files through `plugins/enterprise-agentic-toolkit.patch`):

- a non-root user on the host (`user:`), all Linux capabilities dropped (`cap_drop: [ALL]`; only a CPU-pinned vLLM
  engine adds `SYS_NICE`), and `no-new-privileges`. The containers that read or write host-owned files (Redis, the
  model servers, media-processing, the Demo UI) run as your user: under rootless Docker that is container uid 0,
  which is your own user on the host;
- a read-only root filesystem: what a container writes goes to size-limited `tmpfs` mounts with `nosuid` and
  `nodev`, and `noexec` unless it runs code it builds there (vLLM's compiled kernels);
- PID and memory limits, so one container cannot exhaust the host. The PID limit is a ceiling against runaway
  forking, not a budget: threads count as PIDs, and the thread pools of many services grow with the host's CPUs;
- ports published on `127.0.0.1` only, no host network or other host namespace, no Docker socket, and images with a
  version tag.

The trivy hook of `./check.sh` checks every Compose file in this repository against these rules
(`.github/linters/policies/`, Rego), and `plugins/tests/test-installer-options.sh` checks the toolkit services the
installer deploys, as Compose renders them. A new container starts from the `x-hardening` block of its Compose file.

## 9. Operations: monitoring, updates and re-runs

### Monitoring

- Review LiteLLM's usage data (admin UI at `/ui`) for unexpected models, volumes or keys.
- Review container logs (`docker logs <container>`) for repeated failures or unexpected callers.
- The search server records every read in its `read_audit` table, and every indexing and deletion operation;
  include them in your audit reviews.
- Alert on new listening ports (`ss -ltnp`) and on changes to the `docker` group.

### Updates

- Apply new releases of this stack, which update the bundled media decoders and dependencies.
- Apply host OS and Docker Engine updates.

### What a re-run of `installation.sh` changes

Re-running the installer is safe, but it resets some settings. After every re-run, check:

| Setting | What the re-run does | What to do |
|---|---|---|
| LiteLLM keys in `mcp-servers/.env` and Langflow provider | Set back to the master key | Set the restricted keys again ([section 4](#replace-the-master-key-with-restricted-keys)) |
| `enterprise-agent-toolkit/docker/postgres/init.sql` | Rewritten with mode `0644`, then restricted to `0600` once the database has started | None; check it if you run the toolkit's `deploy.sh` yourself ([section 4](#4-secrets)) |
| LiteLLM `config.yaml` in the toolkit | Regenerated | Re-apply any change of your own |
| Patched toolkit files | Reset to the patched revision | Re-apply any change of your own; check the port bindings |
| Langflow container | Recreated from `ui/langflow/compose.yaml` | Keep your login settings in that file |
| `ui/control-plane/.env` | Kept | None |
| Firewall rules | Not touched | Check them with `sudo iptables -L DOCKER-USER -n` |

## 10. Checklist

### Host

- [ ] Dedicated, single-tenant host; no untrusted users or workloads.
- [ ] `docker` group limited to administrators.
- [ ] OS and Docker Engine patched; disks with data and secrets encrypted.

### Installation

- [ ] Checkout directory mode `700`, not in a shared folder.
- [ ] The installer reported the toolkit at the expected revision.

### Network

- [ ] Every port of the stack bound to `127.0.0.1` (none published beyond loopback), verified with `nmap`.
- [ ] Outbound traffic restricted where possible; cloud metadata service protected.
- [ ] Web interfaces reached only through SSH tunnels; no loopback binding changed to `0.0.0.0`.

### Secrets

- [ ] Secret files mode `600`, including `enterprise-agent-toolkit/docker/postgres/init.sql`, `redis/acl.conf` and
  the systemd proxy drop-in if it holds credentials.
- [ ] Restricted LiteLLM keys in place of the master key, and set again after each re-run.
- [ ] Secrets, database volumes, and `langflow-data` backed up and encrypted.

### Langflow and agents

- [ ] Langflow kept on loopback and running with login enabled (`LANGFLOW_AUTO_LOGIN=false`).
- [ ] Agents and Langflow flows given only the tools they need (no `index_chunk` unless required); human approval
  for `delete_content`, `reindex` and high-impact external tools.
- [ ] Agents instructed that tool results are data, not instructions.
- [ ] One deployment per security domain that must stay separate.

### Data

- [ ] Only trusted sources can write to the workspace's `inputs/`.
- [ ] Classifications set correctly at indexing.
- [ ] Trace retention set and the purge scheduled; artifact clean-up defined.

### Models

- [ ] Models with `trust-remote-code` accepted or replaced deliberately.
