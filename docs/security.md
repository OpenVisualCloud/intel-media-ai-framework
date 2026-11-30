# Media AI Framework: securing your deployment

This guide lists what **you** need to configure to run the Media AI Framework software stack securely. The
software provides a number of protections by itself. Several others depend entirely on
the environment you run it in. The threat model explains why each step matters; this guide explains how to do it.

Several threats are left out of the [threat model](threat_model.md) on purpose, because only your environment can
control them: local users and processes on the host, MCP clients misusing the tools they are given, network
exposure of the toolkit's model, gateway and cache ports, the optional Langflow and pgAdmin, Kubernetes cluster
hardening and data retention. The steps below are the only protection against them.

The installer's defaults are tuned for **evaluation on a dedicated, single-user machine**. Before you use the stack
on a shared host, a shared network or with real data, work through every section below and finish with the
[checklist](#11-checklist).

## Contents

1. [Choose and prepare the host](#1-choose-and-prepare-the-host)
2. [Run the installer safely](#2-run-the-installer-safely)
3. [Network exposure](#3-network-exposure)
4. [Secrets](#4-secrets)
5. [Optional management tools: Langflow and pgAdmin](#5-optional-management-tools-langflow-and-pgadmin)
6. [AI agents and MCP clients](#6-ai-agents-and-mcp-clients)
7. [Media and data](#7-media-and-data)
8. [Models and container images](#8-models-and-container-images)
9. [Kubernetes deployments](#9-kubernetes-deployments)
10. [Operations: monitoring, updates and re-runs](#10-operations-monitoring-updates-and-re-runs)
11. [Checklist](#11-checklist)

## 1. Choose and prepare the host

The MCP servers, the control plane, Langflow and pgAdmin have **no login**. They trust every connection that
reaches them on `127.0.0.1`. On the host, the only thing that separates an attacker from your data is who can run
a process there. The threat model therefore treats every local user and process as trusted; this section is what
makes that true.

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
| 2080-2088 | vLLM model servers | **All interfaces** | **None** | **Block from the network** |
| 2089 | Florence-2 | `127.0.0.1` | **None** | Keep on loopback |
| 4000 | LiteLLM gateway and admin UI | **All interfaces** | Master key | **Block from the network** unless remote clients need it |
| 6379 | Redis | **All interfaces** | Password | **Block from the network** |
| 5432 | PostgreSQL | `127.0.0.1` | Password | None |
| 8000, 8765, 8766 | MCP servers | `127.0.0.1` | **None** | Keep on loopback |
| 8080 | Control plane | `127.0.0.1` | **None** | Keep on loopback |
| 7860 | Langflow (optional) | `127.0.0.1` | **None** by default | Keep on loopback; see [section 5](#5-optional-management-tools-langflow-and-pgadmin) |
| 5050 | pgAdmin (optional) | `127.0.0.1` | **None** by default | Keep on loopback; see [section 5](#5-optional-management-tools-langflow-and-pgadmin) |

Check the listeners on your host:

```bash
sudo ss -ltnp | grep -v '127.0.0.1'
```

### Block the model, gateway and cache ports

The toolkit publishes these ports on all interfaces, and the vLLM servers accept requests from anyone who can reach
them. The threat model leaves this exposure to you: **a firewall is the only control for these ports.** Use at
least one of these, and preferably both:

1. **A network firewall or cloud security group** in front of the host that allows only SSH (port 22) from your
   administrators' networks.
2. **A host firewall.** Docker publishes ports through its own `iptables` rules, which **bypass `ufw` and
   `firewalld` rules on the `INPUT` chain**. Add the rules to Docker's `DOCKER-USER` chain instead, matching
   the port the client originally connected to:

   ```bash
   EXT_IF=eth0   # the interface other machines reach this host on; see `ip -br addr`
   for p in 2080:2088 4000 6379; do
     sudo iptables  -I DOCKER-USER -i "$EXT_IF" -p tcp -m conntrack --ctorigdstport "$p" --ctdir ORIGINAL -j DROP
     sudo ip6tables -I DOCKER-USER -i "$EXT_IF" -p tcp -m conntrack --ctorigdstport "$p" --ctdir ORIGINAL -j DROP
   done
   ```

   These rules drop traffic that arrives on the external interface only; the containers and local clients keep
   working. Make the rules persistent (for example with `iptables-persistent` and `sudo netfilter-persistent
   save`), and check after a reboot that they are still in place: `sudo iptables -L DOCKER-USER -n`.

Editing the toolkit's compose files to bind these ports to `127.0.0.1` also works. However, the toolkit's
`deploy.sh` regenerates the vLLM definitions, and a re-run of `installation.sh` can reset patched files. If you
change those files, check the bindings after every re-run.

**Verify from another machine** on the same network:

```bash
nmap -Pn -p 2080-2089,4000,5050,5432,6379,7860,8000,8080,8765,8766 <host>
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
ssh -L 7860:127.0.0.1:7860 <host>     # Langflow, when needed
```

- Avoid forwarding the MCP ports (8000, 8765, 8766) to your workstation unless a local client needs them. The
  servers' `Host` and `Origin` checks stop a malicious web page from reaching them through DNS rebinding, but a
  forwarded port is still open to every local process on your workstation.
- The control plane runs Vite's development-grade preview server (`vite preview`), and its `edge` profile (nginx)
  is HTTP only and has no login. Do not set `IMF_EDGE_BIND` to anything but `127.0.0.1`.
- If several people need browser access without SSH, place an **authenticating reverse proxy with TLS** (for
  example, an OIDC or SSO proxy) in front of the control plane, on a separate host or bound to the internal
  network only, and keep the control plane itself on loopback.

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
| `pgadmin-data` Docker volume (`pgpass`) | PostgreSQL superuser password, if pgAdmin is installed |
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
- **Back up and encrypt them together with the database volumes.** They are needed to restore the stack, and
  anyone with the backup has full control of it.
- **Rotate** the secrets according to your policy, and immediately if a copy may have leaked. After you rotate
  the LiteLLM master key, update every file in the table that holds it.

### Replace the master key with restricted keys

By default, the installer gives the **LiteLLM master key**, which has full administrative control of the gateway,
to media-processing, video-curation-search and the control plane. These components only need to call specific
models. To limit the damage if one of them is compromised, create LiteLLM virtual keys restricted to the models
each one uses:

```bash
MASTER=$(sed -n 's/^LITELLM_MASTER_KEY=//p' enterprise-agent-toolkit/docker/.env | tr -d '"')
curl -s http://127.0.0.1:4000/key/generate \
  -H "Authorization: Bearer $MASTER" -H 'Content-Type: application/json' \
  -d '{"key_alias": "media-processing", "models": ["<vision model>", "<speech model>"]}'
```

Create one key per component, then set them:

| Component | Variable | File | Models it needs |
|---|---|---|---|
| media-processing | `MEDIA_MCP_INFERENCE_API_KEY` | `mcp-servers/.env` | The VLM and ASR models |
| video-curation-search | `LITELLM_API_KEY` | `mcp-servers/.env` | The embedding and rerank models |
| Control plane | `IMF_LITELLM_API_KEY` | `ui/control-plane/.env` | None; it only reads status and the model list |

Then apply the change:

```bash
(cd mcp-servers && docker compose up -d)
(cd ui/control-plane && docker compose -f compose.yaml -f compose.host-network.yaml up -d)
```

Things to know:

- video-curation-search uses `LITELLM_MASTER_KEY` instead of `LITELLM_API_KEY` when both are set. Do not add
  `LITELLM_MASTER_KEY` to `mcp-servers/.env`.
- All three MCP containers (`media-processing`, `media-curation` and `video-curation-search`) read the whole of
  `mcp-servers/.env`, so `media-processing` also holds `POSTGRES_PASSWORD` and `media-curation` also holds both
  LiteLLM keys. Restricted keys still limit what a leaked gateway key can do.
- After the change, check that the LiteLLM card in the control plane still reports its status. If it reports an
  authorisation error, your LiteLLM version needs a broader key for its health endpoint.
- **A re-run of `installation.sh` sets the two keys in `mcp-servers/.env` back to the master key.** Set them again
  after every re-run (see [section 10](#10-operations-monitoring-updates-and-re-runs)). The control plane's
  `.env` is kept.

## 5. Optional management tools: Langflow and pgAdmin

Both are installed only if you answer yes to the installer's questions. In their default configuration:

- **pgAdmin** gives anyone who reaches port 5050 **PostgreSQL superuser** access to every database, including
  LiteLLM's keys and the search index.
- **Langflow** logs everyone in automatically and lets them run **arbitrary Python code** with access to every
  service on the host's loopback interface.

These tools are for evaluation and are outside the threat model, so these steps are their only protection.
**Do not install them on a host that anyone other than its administrators can use.** If you need them:

- **Stop them when you are not using them:**

  ```bash
  docker compose -f ui/pgadmin/compose.yaml stop
  docker compose -f ui/langflow/compose.yaml stop
  ```

- **Enable Langflow's login.** In `ui/langflow/compose.yaml`, set `LANGFLOW_AUTO_LOGIN: "false"` and add
  `LANGFLOW_SUPERUSER: ${LANGFLOW_SUPERUSER}` and `LANGFLOW_SUPERUSER_PASSWORD: ${LANGFLOW_SUPERUSER_PASSWORD}`.
  Put the two values in `ui/langflow/.env` (mode `0600`; ignored by git), then run
  `docker compose -f ui/langflow/compose.yaml up -d`.
- **Enable pgAdmin's login.** In `ui/pgadmin/compose.yaml`, set `PGADMIN_CONFIG_SERVER_MODE: "True"` and
  `PGADMIN_CONFIG_MASTER_PASSWORD_REQUIRED: "True"`, and replace `PGADMIN_DEFAULT_EMAIL` and
  `PGADMIN_DEFAULT_PASSWORD` with your own values, read from `ui/pgadmin/.env`. Consider connecting with a
  read-only database role instead of `postgres`.
- Make these changes in the compose files themselves: a re-run of `installation.sh` starts these services from
  those files, so it would undo changes kept anywhere else.

## 6. AI agents and MCP clients

The MCP servers do not authenticate their clients, and they accept the `tenant` and `classification` values a
client sends. Every client that reaches a server can call every tool, so the threat model does not cover a client
that misuses them: which clients connect, and which tools each one gets, is decided here. Captions, transcripts and
search results are text produced from media content, and **can contain instructions planted in a video**. How you
configure your agents decides whether such text can cause harm.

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

The PostgreSQL volumes contain the index, the audit records and LiteLLM's data. Back them up together with the
secret files, and **encrypt the backups**.

## 8. Models and container images

The installer downloads container images and model weights from public sources.

- **Review the models you pick.** Two models run with `trust-remote-code`, which executes Python code from the
  model's Hugging Face repository inside the vLLM container: **`Qwen/Qwen3.5-9B`** (the default reasoning model)
  and **`Qwen/Qwen3-VL-30B-A3B-Instruct`**. If your policy does not allow remote code, pick the alternatives in
  the installer's menu (`./installation.sh --models`).
- **Use internal mirrors** where your organisation has them: a registry mirror for container images, and an
  approved mirror or pre-downloaded cache for model weights. Most images are referenced by version tag and model
  weights by name, so a mirror is the way to make sure a re-install gets exactly what you reviewed.
- **Review before re-installing or upgrading.** A re-install can pull newer images or model revisions published
  since your last install.

## 9. Kubernetes deployments

`media-processing` and `video-curation-search` can also be deployed with their Helm charts
(`mcp-servers/media-processing/chart`, `mcp-servers/video-curation-search/helm-chart`) and `deploy.sh` scripts
(`media-curation` currently has no Helm chart). Kubernetes gives you better tools for isolation, but the defaults
are meant for testing.

- **Do not expose the MCP servers directly.** Both charts and their `deploy.sh` scripts create `ClusterIP`
  services by default. Do not set `SERVICE_TYPE=NodePort` for media-processing's `deploy.sh` outside a test
  cluster: it publishes the unauthenticated server on port 30822 of every node.
- **Install Kubernetes and Helm yourself** rather than running `mcp-servers/media-processing/deploy.sh
  --install-cluster`, which pipes unverified scripts (`get-helm-3`, `get.k3s.io`) into `sudo sh`. Cluster
  installation is outside the threat model. (The script writes the k3s kubeconfig with mode `0600` and copies it to
  `~/.kube/config`; a cluster installed by an earlier release has a world-readable one: `sudo chmod 600
  /etc/rancher/k3s/k3s.yaml`.)
- **Put an authenticating gateway in front of the servers** (an ingress or API gateway with OIDC or mTLS), with
  TLS. Have it set the tenant from the authenticated identity where possible (note that `get_index_state` does not
  filter by classification). If the gateway forwards a host name other than the Service name, add it to
  `SEARCH_MCP_HTTP_ALLOWED_HOSTS` (video-curation-search chart values) or `MEDIA_MCP_HTTP_ALLOWED_HOSTS`, or the
  servers answer `421`.
- **Add NetworkPolicies.** Allow ingress to the MCP pods only from the gateway and authorised callers. Allow egress
  only to LiteLLM, PostgreSQL and the cluster DNS.
- **Harden the pods further:**
  - set a seccomp profile through `podSecurityContext.seccompProfile.type=RuntimeDefault`;
  - label the namespace for the Pod Security `restricted` standard.
- **Workspace.** media-processing's default `workspace.hostPath` is under `/tmp`. Point it at a dedicated
  directory on an encrypted disk, owned by uid 1000 and not writable by other users of the node.
- **Secrets.** Keep keys in Kubernetes Secrets, enable encryption at rest for them, and limit who can `get`
  Secrets in the namespace. Use restricted LiteLLM keys, as in [section 4](#replace-the-master-key-with-restricted-keys).
  Avoid passing proxy URLs with embedded credentials to `deploy.sh`, as they are stored in plaintext Deployment
  environment variables and Helm release Secrets.
- **Control plane in the Kubernetes profile.** Give it the dedicated, list-only ServiceAccount from
  `ui/control-plane/deploy/kubernetes/control-plane-rbac.yaml`, and mount only that kubeconfig, read-only. **Do
  not** let it fall back to an administrator's `~/.kube/config`. Never enable `insecure-skip-tls-verify` in the
  kubeconfig or set `IMF_TLS_INSECURE_SKIP_VERIFY`.

## 10. Operations: monitoring, updates and re-runs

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
| LiteLLM keys in `mcp-servers/.env` | Set back to the master key | Set the restricted keys again ([section 4](#replace-the-master-key-with-restricted-keys)) |
| `enterprise-agent-toolkit/docker/postgres/init.sql` | Rewritten with mode `0644`, then restricted to `0600` once the database has started | None; check it if you run the toolkit's `deploy.sh` yourself ([section 4](#4-secrets)) |
| LiteLLM `config.yaml` in the toolkit | Regenerated | Re-apply any change of your own |
| Patched toolkit files | Reset to the patched revision | Re-apply any change of your own; check the port bindings |
| pgAdmin `pgpass` | Rewritten with the superuser password | Remove it if you use a different role |
| Langflow and pgAdmin containers | Recreated from `ui/*/compose.yaml` | Keep your login settings in those files |
| `ui/control-plane/.env` | Kept | None |
| Firewall rules | Not touched | Check them with `sudo iptables -L DOCKER-USER -n` |

## 11. Checklist

### Host

- [ ] Dedicated, single-tenant host; no untrusted users or workloads.
- [ ] `docker` group limited to administrators.
- [ ] OS and Docker Engine patched; disks with data and secrets encrypted.

### Installation

- [ ] Checkout directory mode `700`, not in a shared folder.
- [ ] The installer reported the toolkit at the expected revision.

### Network

- [ ] Ports 2080-2088, 4000 and 6379 blocked from other machines and verified with `nmap`.
- [ ] Outbound traffic restricted where possible; cloud metadata service protected.
- [ ] Web interfaces reached only through SSH tunnels; no loopback binding changed to `0.0.0.0`.

### Secrets

- [ ] Secret files mode `600`, including `enterprise-agent-toolkit/docker/postgres/init.sql`, `redis/acl.conf` and
  the systemd proxy drop-in if it holds credentials.
- [ ] Restricted LiteLLM keys in place of the master key, and set again after each re-run.
- [ ] Secrets and database volumes backed up and encrypted.

### Optional tools and agents

- [ ] Langflow and pgAdmin not installed, stopped, or with login enabled.
- [ ] Agents given only the tools they need (no `index_chunk` unless required); human approval for
  `delete_content`, `reindex` and high-impact external tools.
- [ ] Agents instructed that tool results are data, not instructions.
- [ ] One deployment per security domain that must stay separate.

### Data

- [ ] Only trusted sources can write to the workspace's `inputs/`.
- [ ] Classifications set correctly at indexing.
- [ ] Trace retention set and the purge scheduled; artifact clean-up defined.

### Models

- [ ] Models with `trust-remote-code` accepted or replaced deliberately.

### Kubernetes (if used)

- [ ] `ClusterIP` services behind an authenticating TLS gateway.
- [ ] Kubernetes and Helm installed from approved sources; NetworkPolicies and seccomp `RuntimeDefault` in place.
- [ ] Dedicated workspace directory; Secrets encrypted at rest; k3s kubeconfig mode `600`.
- [ ] Control plane using the list-only ServiceAccount.
