# Media AI Framework: Deployment Security Guide

This document specifies the host, network, secret, and operational controls required to deploy the Media AI Framework
securely. Default installer settings target single-user evaluation on a dedicated host. Complete all sections and the
[checklist](#10-checklist) before deploying on a shared host or on a shared network. This release is for evaluation and
testing only: do not deploy it in production or with production data. For threat rationale, see
[threat_model.md](threat_model.md).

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

- Deploy on a dedicated, single-tenant host with no untrusted local user accounts or untrusted workloads (including
  other containers).
- Restrict `docker` group membership to stack administrators:

  ```bash
  getent group docker
  sudo gpasswd -d <user> docker
  ```

- Apply host OS and Docker Engine security updates regularly.
- Encrypt disks storing the checkout directory, the Docker data root (`docker info -f '{{.DockerRootDir}}'`), and the
  media workspace.
- Restrict SSH access to administrators using key-based authentication.

## 2. Run the installer safely

- Run `installation.sh` as a non-root administrator account from a private checkout directory outside shared or
  synchronized folders:

  ```bash
  chmod 700 <checkout-directory>
  ```

- The installer runs the toolkit only at the commit it pins (`TK_REF` in `installation.sh`), with
  `plugins/enterprise-agentic-toolkit.patch` applied. Do not edit `enterprise-agent-toolkit/` or check out other
  commits there; make changes in this repository instead. If the installer stops because that checkout is at another
  commit, follow the steps it prints. To check it yourself, compare `git -C enterprise-agent-toolkit rev-parse --short
  HEAD` with `TK_REF`.
- Pre-install Docker from approved OS packages, and pre-install `yq` and `uv` in `~/.local/bin` if organizational
  policy prohibits installer downloads.
- Avoid embedding credentials in proxy URLs; if unavoidable, purge installation logs after deployment.
- If a Hugging Face token is required, provision a dedicated, fine-grained, read-only token.

## 3. Network exposure

### Listening ports

| Port | Service | Bind Address | Authentication | Required Action |
|---|---|---|---|---|
| 4000 | LiteLLM gateway and admin UI | `127.0.0.1` (`LITELLM_BIND_ADDR`) | Master key | Keep on loopback unless remote clients require access |
| 5432 | PostgreSQL | `127.0.0.1` | Password | Keep on loopback |
| 8000, 8765, 8766 | MCP servers | `127.0.0.1` | None | Keep on loopback |
| 8080 | Control plane | `127.0.0.1` | Password | Keep on loopback |
| 7860 | Langflow | `127.0.0.1` | Password | Keep on loopback ([section 5](#5-langflow)) |
| 5050 | pgAdmin | `127.0.0.1` | Password | Keep on loopback |
| 5173 | Demo UI | `127.0.0.1` | Password | Keep on loopback |

Redis (`6379`) and model servers (vLLM, Florence-2) are not published to the host; they run on internal Docker
networks and are accessed exclusively through LiteLLM. No container uses host networking.

Audit non-loopback listeners (no stack services should appear):

```bash
sudo ss -ltnp | grep -v '127.0.0.1'
```

### Network segmentation

Containers are isolated into separate Docker networks according to communication requirements:

| Network | Members | Internal (no outbound route) |
|---|---|---|
| `docker_agentic-net` | LiteLLM, MCP servers, Control Plane, Langflow, pgAdmin, Demo UI | No |
| `docker_db-net` | PostgreSQL, Redis, LiteLLM, `video-curation-search`, `media-curation`, pgAdmin, Demo UI | Yes |
| `docker_model-net` | vLLM servers, Florence-2, LiteLLM | Yes |
| `docker_db-host` | PostgreSQL only (for `127.0.0.1:5432` host port publishing) | No |

This topology prevents `media-processing` (which parses untrusted media) and Langflow (which executes user-defined
code) from accessing PostgreSQL directly, restricts model server access to LiteLLM, and blocks outbound internet
access from model servers (weights are downloaded on the host by the installer). Because `video-curation-search` and
`media-curation` do not enforce authentication, components on `docker_agentic-net` can still invoke their MCP tools
([section 6](#6-ai-agents-and-mcp-clients)). Network segmentation is enforced by Trivy policies in
`.github/linters/policies/`. Benchmarks (`tests/scenarios/bench`) reach model servers via a temporary relay
(`tests/docs/benchmarks.md`).

### Firewall configuration

All published ports bind to `127.0.0.1`, preventing external network access by default. As defense in depth, maintain
a network firewall or cloud security group allowing only SSH (port 22) from administrator networks. If a binding is
widened (for example, `LITELLM_BIND_ADDR=0.0.0.0` in `enterprise-agent-toolkit/docker/.env`), enforce host-level rules
on Docker's `DOCKER-USER` chain (Docker bypasses `ufw` and `firewalld` `INPUT` rules):

```bash
EXT_IF=eth0   # external interface from `ip -br addr`
sudo iptables  -I DOCKER-USER -i "$EXT_IF" -p tcp -m conntrack --ctorigdstport 4000 --ctdir ORIGINAL -j DROP
sudo ip6tables -I DOCKER-USER -i "$EXT_IF" -p tcp -m conntrack --ctorigdstport 4000 --ctdir ORIGINAL -j DROP
```

Persist the rules (e.g., via `iptables-persistent` and `sudo netfilter-persistent save`) and verify persistence after
reboot (`sudo iptables -L DOCKER-USER -n`).

Verify from an external host that all ports report `filtered` or `closed`:

```bash
nmap -Pn -p 2080-2089,4000,5050,5173,5432,6379,7860,8000,8080,8765,8766 <host>
```

### Outbound traffic and remote access

- Restrict container and host outbound traffic to approved destinations or the configured proxy after installation.
- Enforce token-authenticated cloud instance metadata (e.g., AWS IMDSv2) and block `169.254.169.254` where possible.
- Retain `127.0.0.1` bindings for all loopback services. Access web interfaces over SSH tunnels:

  ```bash
  ssh -L 8080:127.0.0.1:8080 <host>     # Control plane
  ssh -L 7860:127.0.0.1:7860 <host>     # Langflow
  ```

- Do not forward MCP ports (`8000`, `8765`, `8766`) unless required by a local client.
- For multi-user browser access without SSH, place an authenticating TLS reverse proxy (e.g., OIDC/SSO) in front of
  the loopback services.

## 4. Secrets

### Secret locations

| Location | Contents |
|---|---|
| `enterprise-agent-toolkit/docker/.env`, `vault.yml` | LiteLLM master/salt keys, database and Redis passwords |
| `enterprise-agent-toolkit/docker/postgres/init.sql` | Cleartext PostgreSQL role passwords |
| `enterprise-agent-toolkit/docker/redis/acl.conf` | SHA-256 hashes of Redis ACL passwords |
| `enterprise-agent-toolkit/docker/config.cfg` | Hugging Face token, proxy URL |
| `mcp-servers/.env`, `mcp-servers/.env.local` | Database password, LiteLLM key, proxy URL |
| `ui/control-plane/.env`, `ui/demo/.env`, `ui/langflow/.env`, `ui/pgadmin/.env` | UI login passwords, control plane LiteLLM key |
| `langflow-data` Docker volume | Langflow SQLite database, stored LiteLLM key, flow API keys |
| `docker.service.d/imf-proxy.env` (in `/etc/systemd/system/`, or `~/.config/systemd/user/` with rootless Docker), `~/.docker/config.json` | Proxy URL (if configured) |

### Secret protection

- Enforce mode `0600` on all secret files (re-check after any standalone run of toolkit `deploy.sh`):

  ```bash
  cd <checkout-directory>
  chmod 600 enterprise-agent-toolkit/docker/{.env,vault.yml,config.cfg,postgres/init.sql,redis/acl.conf} \
    mcp-servers/.env mcp-servers/.env.local ui/control-plane/.env
  ```

- The installer gives the Docker daemon its proxy through `imf-proxy.env`, mode `0600`, which `imf-proxy.conf` names
  in `EnvironmentFile=`. It does not use `Environment=` lines, because `systemctl show docker` shows them to every
  local user, with any proxy password. An `imf-proxy.conf` from an older install is rewritten on the next run; with
  rootless Docker, the installer asks you to remove the one an older install left under `/etc/systemd/system`.

- Recreate the PostgreSQL volume only through `installation.sh`.
- Exclude secret files from version control and file copies.
- Back up and encrypt secret files together with the PostgreSQL and `langflow-data` volumes.
- Rotate secrets per policy and immediately upon suspected exposure; update all locations listed above after rotating
  the LiteLLM master key.

### Restricted keys, one per component

The LiteLLM master key grants full administrative control over the gateway and is provided only to the Control Plane
(which reads LiteLLM admin routes). For all other components, `installation.sh` provisions dedicated LiteLLM virtual
keys scoped to the models each component requires and replaces them on every run. Langflow's key covers every model,
including ones added later, so custom models appear in the Agent's model list, but only model routes such as
`/v1/models` and `/v1/chat/completions`, never admin routes:

| Component | Variable | Location | Key Scope |
|---|---|---|---|
| `media-processing` | `MEDIA_MCP_INFERENCE_API_KEY` | `mcp-servers/.env` | Selected VLM and ASR models |
| `video-curation-search` | `LITELLM_API_KEY` | `mcp-servers/.env` | Selected embedding and reranker models |
| Langflow | `VLLM_API_KEY` | Langflow provider settings | All models; model routes only (`llm_api_routes`) |
| Demo UI | `LITELLM_API_KEY` | `ui/demo/.env` | Selected models and `/v1/model/info` route only |
| Control plane | `IMF_LITELLM_API_KEY` | `ui/control-plane/.env` | Unrestricted (master key) |

- MCP Compose services explicitly declare only the environment variables they require rather than loading all of
  `mcp-servers/.env` via `env_file`, ensuring `media-processing` does not receive `POSTGRES_PASSWORD` or search keys,
  and `media-curation` receives no LiteLLM keys. Shell-exported variables take precedence over `.env`. Trivy policies
  verify this isolation.
- Do not add `LITELLM_MASTER_KEY` to `mcp-servers/.env`; `video-curation-search` prefers it over `LITELLM_API_KEY`.

## 5. Langflow

- Keep Langflow (`127.0.0.1:7860`) bound to loopback with authentication enabled (`LANGFLOW_AUTO_LOGIN=false`).
  Authenticated users can execute arbitrary Python code inside the Langflow container with access to services on
  `docker_agentic-net`.
- If changing Langflow or pgAdmin passwords after initial volume creation, update them in both the UI and the
  corresponding `.env` file.
- For pgAdmin, set `PGADMIN_CONFIG_MASTER_PASSWORD_REQUIRED: "True"` and use a read-only database role where write
  access is not required.
- Keep `LANGFLOW_SSRF_ALLOWED_HOSTS` restricted to LiteLLM and the three MCP servers by container name (the default)
  so flows cannot target other internal addresses.
- Langflow's LiteLLM key reaches every model but no admin route ([section 4](#restricted-keys-one-per-component)).
  Each run of `installation.sh` ticks the Reasoning picks in Langflow's model list and unticks the other picks; tick
  or untick models added later yourself.
- Make persistent Langflow configuration changes directly in `ui/langflow/compose.yaml`.

## 6. AI agents and MCP clients

- Connect only trusted MCP clients running on the host or over SSH tunnels.
- Restrict each agent to the minimum required tools. State-modifying tools:

  | Server | State-Modifying Tools |
  |---|---|
  | `video-curation-search` | `index_chunk`, `delete_content`, `reindex` |
  | `media-curation` | `start_curation`, `cancel_curation_job` |
  | `media-processing` | `clip_video`, `chunk_video`, `extract_audio`, `sample_frames`, `detect_objects`, `transcribe_audio`, `detect_video_events` |

  Grant read-only query agents only `search`, `retrieve_evidence`, and `get_index_state`.
- Withhold `index_chunk` from all agents except `media-curation`.
- Require human approval for `delete_content`, `reindex`, and high-impact external tools (shell, filesystem, email,
  web). Do not combine media-derived text tools with high-impact tools in unattended agents.
- Configure agent system prompts to treat captions, transcripts, OCR text (`run_frame_ocr`), and search results
  strictly as untrusted data, never as executable instructions.
- Keep `MEDIA_MCP_HTTP_ALLOWED_ORIGINS`, `CURATION_MCP_HTTP_ALLOWED_ORIGINS`, and `SEARCH_MCP_HTTP_ALLOWED_ORIGINS`
  empty in `mcp-servers/.env`. Add hostnames to `*_HTTP_ALLOWED_HOSTS` only when explicitly required (empty entries
  and `*` are rejected at startup).
- Configure `DEFAULT_ALLOWED_CLASSIFICATIONS` as narrowly as operational requirements allow.
- Deploy a separate stack instance for each organization or security domain requiring data isolation.

## 7. Media and data

### Media intake

- Accept media exclusively from trusted sources and restrict write access to `inputs/`:

  ```bash
  chmod 750 <workspace> <workspace>/inputs
  ```

- Store the media workspace on an encrypted disk.
- Reduce `MEDIA_MCP_MAX_SOURCE_BYTES` in `mcp-servers/.env` if source files are smaller than the 2 GiB default.
- Assign accurate `classification` labels when indexing content.

### Retention and deletion

- Configure `SEARCH_TRACE_RETENTION_DAYS` in `mcp-servers/.env`, recreate containers with
  `(cd mcp-servers && docker compose up -d)`, and schedule trace purging (e.g., via cron):

  ```bash
  cd <checkout-directory>/mcp-servers && docker compose exec -T video-curation-search python -m search.purge_traces
  ```

- Delete indexed content using `delete_content`, then remove corresponding files from `artifacts/` per retention
  policy and monitor free disk space.
- Include `read_audit`, indexing records, and curation job tables in database retention procedures.
- Back up and encrypt PostgreSQL volumes, `langflow-data`, and secret files together.

## 8. Models and container images

- The installer does not start any model with `trust-remote-code`. Both vLLM and Florence-2 load models exclusively
  with built-in code; models requiring custom repository code do not load. Review all custom code before adding a
  model that requires `trust-remote-code`.
- Configure internal container registry mirrors and approved model caches or mirrors to ensure reproducible
  deployments.
- Review container image tags and model revisions before re-installing or upgrading.
- Scan the images for known vulnerabilities before a release and at least every 30 days:
  `.github/scripts/scan-images.sh` ([contributing.md](contributing.md#image-vulnerability-scans)).

### Container hardening

All stack containers apply a shared hardening baseline defined via an `x-hardening` anchor in each Compose file (and
applied to toolkit services via `plugins/enterprise-agentic-toolkit.patch`):

- Non-root execution on the host (`user:`), all Linux capabilities dropped (`cap_drop: [ALL]`, with `SYS_NICE` added
  only for CPU-pinned vLLM engines), and `no-new-privileges`. Services that access host-owned files (Redis, model
  servers, `media-processing`, Demo UI) run as the installing user.
- Read-only root filesystems, with writable state restricted to size-limited `tmpfs` mounts using `nosuid` and
  `nodev` (plus `noexec`, except where vLLM compiles runtime kernels).
- PID and memory limits to prevent host resource exhaustion.
- Loopback-only (`127.0.0.1`) port publishing, no host network or host namespaces, no Docker socket mounts, and
  version-tagged images.

Trivy Rego policies (`.github/linters/policies/`) enforce these controls across repository Compose files via
`./check.sh`, and `plugins/tests/test-installer-options.sh` validates rendered toolkit services.

## 9. Operations: monitoring, updates and re-runs

### Monitoring

- Audit LiteLLM usage via `/ui` for unauthorized models, keys, or request volumes.
- Review container logs (`docker logs <container>`) and the search server's `read_audit`, indexing, and deletion
  records.
- Alert on new listening ports (`ss -ltnp`) and `docker` group membership changes.

### Updates

- Apply Media AI Framework releases, host OS patches, and Docker Engine updates promptly.

### Installer re-runs

Verify the following settings after every `installation.sh` re-run:

| Setting | Re-run Effect | Required Action |
|---|---|---|
| LiteLLM keys (`media-processing`, `video-curation-search`, Langflow, Demo UI) | Regenerated and scoped to selected models (Langflow: all models, model routes only) | None; manually broadened keys are re-scoped ([section 4](#restricted-keys-one-per-component)) |
| `enterprise-agent-toolkit/docker/postgres/init.sql` | Restricted to `0600` after DB start | Re-verify `0600` if `deploy.sh` is run standalone |
| Toolkit LiteLLM `config.yaml` and patched files | Regenerated / reset | Re-apply custom changes |
| Langflow container | Recreated from `ui/langflow/compose.yaml` | Maintain custom settings in `ui/langflow/compose.yaml` |
| `ui/control-plane/.env` | Preserved | None |
| Firewall rules | Unchanged | Verify with `sudo iptables -L DOCKER-USER -n` |

## 10. Checklist

### Host

- [ ] Dedicated, single-tenant host; no untrusted users or workloads.
- [ ] `docker` group restricted to administrators.
- [ ] Host OS and Docker Engine patched; data and secret disks encrypted.

### Installation

- [ ] Checkout directory mode `0700`, outside shared folders.
- [ ] Enterprise Agent Toolkit verified at expected revision (`10823d3`, v2.0.1).

### Network

- [ ] All stack ports bound exclusively to `127.0.0.1` (no non-loopback listeners), verified with `nmap`.
- [ ] Outbound traffic restricted; cloud metadata service protected.
- [ ] Web UIs accessed only via SSH tunnels or an authenticating TLS reverse proxy; loopback bindings preserved.

### Secrets

- [ ] Secret files set to mode `0600` (including `postgres/init.sql`, `redis/acl.conf`, and credentialed proxy files).
- [ ] Component-scoped LiteLLM virtual keys verified (master key restricted to Control Plane).
- [ ] Secrets, database volumes, and `langflow-data` backed up and encrypted.

### Langflow and agents

- [ ] Langflow on loopback with login enabled (`LANGFLOW_AUTO_LOGIN=false`).
- [ ] Least-privilege MCP tool access enforced; `index_chunk` restricted; human approval required for `delete_content`,
  `reindex`, and high-impact external tools.
- [ ] Agent system prompts treat tool outputs as untrusted data.
- [ ] Separate deployment per security domain.

### Data

- [ ] `inputs/` restricted to trusted sources (`chmod 750`).
- [ ] Content classifications verified at indexing.
- [ ] Trace retention configured and purge scheduled; artifact cleanup defined.

### Models

- [ ] Any custom model requiring `trust-remote-code` reviewed and explicitly approved.
