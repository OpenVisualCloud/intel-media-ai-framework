# Threat model

This document describes:

- what the stack is built from;
- which trust domains it spans;
- where it can be attacked, and how;
- which protections the software provides and which depend on how **your environment** is configured.

The practical steps that follow from it are in [security.md](security.md).

The model covers the single-host stack that [`installation.sh`](../installation.sh) deploys (see
[installation.md](installation.md)), and the optional Kubernetes deployment of `media-processing` and
`video-curation-search` through their Helm charts (`media-curation` currently has no Helm chart). It describes this
release; review it again when you upgrade, add components or change how the stack is reached.

## Contents

1. [System overview](#1-system-overview)
2. [Shared responsibility](#2-shared-responsibility)
3. [Assets](#3-assets)
4. [Threat actors](#4-threat-actors)
5. [Trust domains](#5-trust-domains)
6. [Architecture diagram: trust domains, attack surfaces and attack vectors](#6-architecture-diagram)
7. [Indirect prompt injection](#7-indirect-prompt-injection)
8. [Attack surfaces](#8-attack-surfaces)
9. [Attack vectors and threats](#9-attack-vectors-and-threats)
10. [Built-in security controls](#10-built-in-security-controls)
11. [Known limitations](#11-known-limitations)
12. [Environment assumptions](#12-environment-assumptions)

## 1. System overview

The Media AI Framework, powered by Intel(R) Agentic Toolkit, exposes media processing, curation and search to AI
agents as [Model Context Protocol](https://modelcontextprotocol.io/) (MCP) tools, backed by models that run on your
host.

| Component | Role | Listens on (single-host install) | Login |
|---|---|---|---|
| media-processing MCP server | 13 tools that probe, sample, clip, chunk, detect, track, OCR, caption and transcribe media with GStreamer / DL Streamer; sends frames and audio to the model gateway | `127.0.0.1:8765` | None |
| media-curation MCP server | Runs "index this video" as a background job: calls media-processing, then search's `index_chunk` | `127.0.0.1:8766` | None |
| video-curation-search MCP server | Search over indexed video moments; also indexes, deletes, re-indexes and creates text embeddings | `127.0.0.1:8000` | None |
| PostgreSQL + pgvector | Search index, curation job store, LiteLLM's own database | `127.0.0.1:5432` | Password |
| LiteLLM gateway | OpenAI-compatible gateway in front of every model; admin UI at `/ui` | **all interfaces**, port 4000 | Master key |
| vLLM model servers | Reasoning, embedding, rerank, speech recognition and vision models | **all interfaces**, ports 2080-2088 | **None** |
| Florence-2 server | Lightweight vision-language model | **all interfaces**, port 2089 | **None** |
| Redis | LiteLLM cache | **all interfaces**, port 6379 | Password |
| Control plane | Web dashboard with platform status (served by Vite's dev-grade preview server); reads LiteLLM, MCP health and (optionally) Kubernetes | `127.0.0.1:8080` (host network) | **None** |
| Langflow (optional) | Visual agent-flow builder | `127.0.0.1:7860` (host network) | **None** (auto-login) |
| pgAdmin (optional) | Database administration with a saved Postgres superuser login | `127.0.0.1:5050` (host network) | **None** |
| Installer | `installation.sh` and `mcp-servers/up.sh`: fetch and patch the Enterprise Agent Toolkit, generate secrets, build and start every container | n/a (runs as you, uses `sudo`) | n/a |

LiteLLM, vLLM, Redis and PostgreSQL come from the
[Enterprise Agent Toolkit](https://github.com/intel/enterprise-agent-toolkit), which the installer fetches at a
fixed revision and patches.

**Main data path.** An agent asks media-curation to index a `workspace://inputs/...` video. media-curation calls
media-processing, which reads the file from the workspace, decodes it and sends frames and audio through LiteLLM
to a vision or speech model. The resulting captions and transcripts go to video-curation-search, which embeds and
stores them in PostgreSQL. Later, an agent calls `search`, and the stored text comes back into the agent's
context.

## 2. Shared responsibility

The stack's security comes partly from the software and partly from the environment you run it in. Several
important protections are **not** enforced by the software at all; they hold only if your environment provides
them. The table shows who is responsible for each protection.

| Protection | Software | Your environment | Notes |
|---|---|---|---|
| Who can reach model ports (2080-2089), LiteLLM (4000) and Redis (6379) from the network | Binds them to all interfaces | **Host or network firewall** | Docker-published ports bypass `ufw`; see [security.md](security.md#3-network-exposure) |
| Who can call the MCP servers and open the management UIs | Binds them to `127.0.0.1` only | **Single-tenant host**, OS account control, SSH tunnels | None of these have a login; anyone with a shell or process on the host can use them |
| Authentication of MCP clients, tenant and classification enforcement | Not provided | **Authenticating gateway**, trusted clients only | Tenant and classification are caller parameters; `media-curation` job read/cancel take only `job_id`, and `get_index_state` does not filter by classification |
| What an AI agent does with search results, captions and OCR text | Bounds lengths; rejects embedded data URIs in `media-processing` captions and transcripts | **Agent configuration**: tool restrictions, human approval | Media content (captions, transcripts, OCR) can carry instructions; see [section 7](#7-indirect-prompt-injection) |
| Which media enters the workspace | Confines paths, verifies SHA-256, refuses symlinks and remote URLs | **Media intake process**, workspace permissions | Parsers process any file placed in `inputs/` |
| Confidentiality of secrets on disk | Generates them; most files written `0600` | **Host access control**, encrypted disks and backups | `postgres/init.sql` is created `0644` with DB passwords; LiteLLM master key is copied to several files, and `mcp-servers/.env` is shared by all three MCP containers |
| Integrity of downloaded images and models | Offline hash-locked wheelhouse and digest-pinned DL Streamer image for `media-processing`; hash-verified PyPI installs for other Python services; SHA-256 verified `media-processing` models | **Model and image selection**, internal mirrors, upgrade review | Most other images use version tags; three default `media-processing` models download via a container script before SHA-256 checks; two Qwen models run with `trust-remote-code` |
| Data retention | Provides `delete_content` and a trace purge command | **Retention policy and schedule** | Nothing is deleted automatically by default |
| Kubernetes exposure | Hardened pod `securityContext` on `media-processing` and `video-curation-search` charts | **Service type, NetworkPolicy, ingress authentication, TLS, seccomp** | `media-processing` defaults to a NodePort; `video-curation-search` keeps `automountServiceAccountToken` enabled; `media-curation` has no Helm chart |
| Transport encryption | Plain HTTP between components | **Host and network isolation**; TLS at your gateway | Acceptable only while all components share one trusted host or cluster network |

In the diagrams and tables below, controls that **you** provide are labelled **C1** to **C6**. Section 9 rates
whether each attack vector depends on the **Software**, your **Environment**, or **Both**.

## 3. Assets

| ID | Asset | Why it matters |
|---|---|---|
| A1 | Source media in the workspace (`inputs/`) | May be confidential or personal (faces, voices, screens, documents) |
| A2 | Derived data: artifacts, captions, transcripts, detections, embeddings | Same sensitivity as the source media, in searchable form |
| A3 | Search index integrity | Agents act on search results; a poisoned index misleads them |
| A4 | Search traces and read audits | Hold query text that can reveal what users look for; kept indefinitely by default |
| A5 | LiteLLM master key | Full control of the gateway: every model, key management, usage data |
| A6 | PostgreSQL credentials (`postgres` superuser, `agentuser`) and data | Control over A2 to A4 and LiteLLM's own state |
| A7 | Other secrets: Hugging Face token, Redis password, proxy credentials | Account abuse, lateral movement |
| A8 | Model weights and model profiles | Tampered weights or loader code mean code execution or manipulated results |
| A9 | Compute capacity (CPU, about 250 GB RAM) | Exhaustion takes the whole stack down |
| A10 | The host: Docker daemon and the operator account | Membership of the `docker` group is equivalent to root |
| A11 | Kubernetes credentials used by the control plane (Kubernetes profile) | May be powerful if a general-purpose kubeconfig is used |

## 4. Threat actors

| ID | Actor | Capability |
|---|---|---|
| T1 | Remote network attacker | Reaches any port bound to all interfaces: shared LAN, flat lab network, cloud VPC |
| T2 | Malicious or compromised local user or process | Reaches everything on `127.0.0.1`, including services with no login |
| T3 | Malicious web page in an operator's browser | Sends cross-origin requests to `localhost`; attempts DNS rebinding |
| T4 | Malicious content author | Supplies a media file, or text and speech recorded in one, that is later processed |
| T5 | Hijacked AI agent | A legitimate MCP client whose instructions were changed by injected text, and that calls tools with hostile arguments |
| T6 | Compromised upstream supplier | Model repository, container registry, toolkit repository or installer script host |

## 5. Trust domains

A trust domain is a set of components that share one level of trust and one set of controls. Data or calls that
cross from one domain to another cross a **trust boundary**, and that is where checks must happen. The last
column shows who secures each domain.

| ID | Trust domain | Members | Trust level | Secured by |
|---|---|---|---|---|
| TD0 | Internet and suppliers | Hugging Face, container registries, GitHub, PyPI, npm, astral.sh, get.docker.com, storage.openvinotoolkit.org | Untrusted; content pinned or verified where possible | Software (pinning, hashes) and Environment (mirrors, review) |
| TD1 | Shared network | Other machines on the LAN or VPC | Untrusted | **Environment** (firewall, segmentation) |
| TD2 | Operator | Whoever runs `installation.sh`, with `sudo` and `docker` group membership | Fully trusted (root-equivalent) | **Environment** (account control) |
| TD3 | Local host, loopback | Local users, processes and browsers that can reach `127.0.0.1` | **Implicitly trusted by most services**: loopback is their only access control | **Environment** (single-tenant host) |
| TD4 | AI agent / MCP client | Agent runtimes, Langflow flows, IDE assistants | Semi-trusted: may call tools, but its intent can be hijacked | **Environment** (agent configuration) |
| TD5 | Management UIs | Control plane, Langflow, pgAdmin (host network namespace) | Privileged, no login of their own | **Environment** (loopback, SSH tunnels) |
| TD6 | MCP services (`mcp-net` + `agentic-net`) | media-processing, media-curation, video-curation-search (all three share `mcp-servers/.env` and join `agentic-net` in the single-host install) | Trusted code; validates inputs from TD4 | Software |
| TD7 | Model serving (`agentic-net`) | LiteLLM, vLLM, Florence-2, Redis | Trusted code running third-party weights; its output is untrusted text | Software and **Environment** (firewall) |
| TD8 | Data at rest | PostgreSQL, workspace, model cache, `.env` files and toolkit vault | Most sensitive | Software (file modes) and **Environment** (host access, encryption, backups) |
| TD9 | Untrusted media content | The bytes of every input file, including text and speech inside it | **Untrusted** | Software (confinement, verification) and **Environment** (intake) |
| TD10 | Kubernetes cluster (optional) | API server, Helm-deployed MCP servers | Depends on cluster RBAC and network policy | **Environment** |

## 6. Architecture diagram

<!-- Both diagrams are generated by images/diagrams.py; edit the script, run it, and commit the
     script with the SVG files. -->

![Media AI Framework trust domains, attack surfaces and attack vectors](images/threat_model_architecture.svg)

How to read the diagram (the legend at its bottom repeats this):

- **Grey arrows** are legitimate data and control flows.
- **Dashed red arrows** are attack paths. A label names the attack vectors that use the path (`AVn`,
  [section 9](#9-attack-vectors-and-threats)).
- **Red boxes and red-outlined cylinders** are attack surfaces (`ASn`, [section 8](#8-attack-surfaces)). The red
  badges on a surface list the attack vectors that target it.
- **Green hexagons** are controls that **your environment** must provide (`Cn`). An attack path that passes
  through a green hexagon is stopped only if that control is in place.
- **Blue cylinders** are data stores; **yellow pills** are threat actors (`Tn`).
- **Each dashed box** is a trust domain. Brown boxes are untrusted domains outside the host.
- AV5 (indirect prompt injection) starts at the model output and ends at the agent; the full path is in the
  [sequence diagram in section 7](#7-indirect-prompt-injection).

### Trust boundaries

| Boundary | Crossing | Built-in control | Depends on your environment |
|---|---|---|---|
| TD1 to TD7 | Network to model ports | LiteLLM master key on port 4000; Redis password | **C1**: vLLM and Florence-2 have no authentication, so the firewall is the only control |
| TD3 to TD5, TD6, TD8 | Any local process to loopback services | Loopback binding; Host and Origin checks on `media-processing`'s `/mcp` endpoint only | **C2**: no login on the MCP servers, control plane, Langflow or pgAdmin; no Host/Origin check on `media-curation`, `video-curation-search` or `/health` |
| TD4 to TD6 | Agent tool calls | Validated arguments, count and time limits (varies by server) | **C4**: no client authentication; caller chooses tenant and classification; `media-curation` job read/cancel take only `job_id`; `get_index_state` skips classification filtering |
| TD7 to TD4 | Model and OCR output into agent context | Length limits, subtitle escaping; data-URI rejection on `media-processing` captions and transcripts | **C4**: output (including OCR text) is not marked untrusted; the agent must be configured to treat it as data |
| TD9 to TD6 | Media bytes into the parsers | Path confinement, SHA-256 verification, symlink refusal, size limit, unprivileged read-only container | **C5**: any file in `inputs/` is parsed by complex native code |
| TD0 to TD2, TD8 | Code, images and weights into the host | Offline hash-locked wheels and digest-pinned base image for `media-processing`; hash-verified online PyPI installs for other Python services; SHA-256 checks on `media-processing` models | **C6**: other images use version tags; three default `media-processing` models download via a container script before SHA-256 checks; installer fetches `yq` without checksum and pipes `uv`/`get.docker.com` scripts; model weights are not pinned to a revision |
| Outside to TD10 | Network to Kubernetes services | Hardened pod `securityContext` (`media-processing` and `video-curation-search` charts) | **C3**: service type, ingress authentication, NetworkPolicy, TLS; review `deploy.sh` scripts (`media-processing/deploy.sh --install-cluster` writes a `0644` k3s kubeconfig) |

## 7. Indirect prompt injection

The risk most specific to this system is that **media content becomes agent instructions**. Text shown in a frame
or spoken in the audio becomes a caption, an OCR result (`run_frame_ocr`) or a transcript. Captions and transcripts
are indexed and later returned to an agent, while OCR results (and untrusted input filenames or upstream error text
via `get_curation_job`) return directly to the caller, which cannot tell them apart from trusted data. The software
limits the size and shape of this text but cannot judge its intent, so the decisive control is how **you** configure
the agent (C4).

![Indirect prompt injection: from text in a video to an AI agent](images/threat_model_prompt_injection.svg)

## 8. Attack surfaces

"Depends on" shows what keeps each surface safe: the **Software**, your **Environment**, or **Both**.

| ID | Surface | Domain | Exposure | Authentication | Depends on |
|---|---|---|---|---|---|
| AS1 | media-processing MCP endpoint (`/mcp`, `/health`) | TD6 | `127.0.0.1:8765` | None | Both: Host/Origin check on `/mcp` (not `/health`); C2 |
| AS2 | media-curation MCP endpoint (`/mcp`, `/health`) | TD6 | `127.0.0.1:8766` | None | **Environment** (C2) |
| AS3 | video-curation-search MCP endpoint (`/mcp`, `/health`), including `index_chunk`, `delete_content`, `reindex`, `create_text_embedding` | TD6 | `127.0.0.1:8000` | None | **Environment** (C2, C4) |
| AS4 | LiteLLM API and admin UI | TD7 | All interfaces, port 4000 | Master key | Both: key; C1 |
| AS5 | vLLM model servers | TD7 | All interfaces, ports 2080-2088 | **None** | **Environment** (C1) |
| AS6 | Florence-2 chat-completions endpoint, which fetches image URLs it is given | TD7 | All interfaces, port 2089 | **None** | **Environment** (C1) |
| AS7 | Redis | TD7 | All interfaces, port 6379; protected mode off | Password | Both: password; C1 |
| AS8 | PostgreSQL | TD8 | `127.0.0.1:5432` | Password | Both |
| AS9 | Control plane, including its read-only proxy to LiteLLM and the Kubernetes API | TD5 | `127.0.0.1:8080` | **None** | **Environment** (C2) |
| AS10 | Langflow (optional) | TD5 | `127.0.0.1:7860` | **Auto-login** | **Environment** (C2) or enable login |
| AS11 | pgAdmin (optional) | TD5 | `127.0.0.1:5050` | **None**; saved superuser login | **Environment** (C2) or enable login |
| AS12 | Media parsers: GStreamer demuxers and decoders, MP4 and WAV header parsing | TD6 | Any file in `inputs/` | n/a | Both: confinement; C5 |
| AS13 | Model and OCR output returned in tool and search results | TD7 to TD4 | Every caption, transcript, OCR text and search hit | n/a | **Environment** (C4) |
| AS14 | Workspace (`inputs/`, `artifacts/`) | TD8 | Host directory mounted into media-processing | File permissions | Both |
| AS15 | Installation-time downloads: toolkit, container images, model weights, packages, installer scripts | TD0 | Every install and re-install | n/a | Both: pinning; C6 |
| AS16 | Secrets on disk and in container environments (`postgres/init.sql` created `0644`; shared `mcp-servers/.env`) | TD8 | See [security.md](security.md#4-secrets) | File mode `0600` (except `init.sql`, `imf-proxy.conf`) | **Environment** (C2, `chmod`, encryption, backups) |
| AS17 | Kubernetes deployments and `deploy.sh` scripts (`media-processing` and `video-curation-search`) | TD10 | NodePort 30822 (`media-processing`), ClusterIP (`video-curation-search`) | None | **Environment** (C3) |

## 9. Attack vectors and threats

Risk = likelihood × impact for the **default single-host install with no extra environment controls**, rated High
(H), Medium (M) or Low (L). With the controls in [security.md](security.md) in place, most of them drop to Low.
STRIDE: Spoofing, Tampering, Repudiation, Information disclosure, Denial of service, Elevation of privilege.

| ID | Attack vector | Actor | Surface | STRIDE | Built-in controls | Environment controls | Depends on | Risk |
|---|---|---|---|---|---|---|---|---|
| AV1 | **Direct use of model ports**: calls to vLLM or Florence-2 that bypass LiteLLM's key, quotas and logging: free compute, abuse, memory or CPU exhaustion | T1 | AS5, AS6 | S, D, I | None on these ports | C1 firewall | **Environment** | **H** |
| AV2 | **Server-side request forgery (SSRF) and image DoS through Florence-2**: it downloads any image URL in a request (following redirects, with no response or base64 size cap and no decompression-bomb cap), so a caller can reach Redis, LiteLLM, PostgreSQL, other internal hosts or cloud metadata, or exhaust memory | T1; T5 through LiteLLM | AS6 | I, D, E | 30 s download timeout; 8 GiB container memory limit | C1 firewall; outbound filtering for containers; choose another VLM | Both | **H** |
| AV3 | **Unauthenticated MCP use from the host**: any local process can call every tool, including indexing, deletion, embedding and media processing. A malicious web page may reach `media-curation` and `video-curation-search` (and `media-processing`'s `/health`) through DNS rebinding | T2, T3 | AS1, AS2, AS3 | S, T, I, D | Loopback binding; Host and Origin checks on `media-processing`'s `/mcp` endpoint only | C2 single-tenant host; browsers on other machines | **Environment** | M |
| AV4 | **Malicious media file**: exploits a demuxer or decoder bug and gains code execution inside `media-processing`. Because `media-processing` joins `agentic-net` and reads the shared `mcp-servers/.env`, compromise also exposes `POSTGRES_PASSWORD` (write access to `agentdb`), `LITELLM_API_KEY`, and direct unauthenticated access to vLLM and Florence-2 | T4 | AS12 | T, E, I | Workspace confinement, SHA-256 check, non-root user, read-only root file system, all capabilities dropped, no privilege escalation | C5 trusted intake; patch the host; seccomp in Kubernetes | Both | M |
| AV5 | **Indirect prompt injection**: text visible in frames (via captions or `run_frame_ocr`) or spoken in audio becomes captions, OCR text and transcripts, is indexed or returned directly, and reaches agents as data they may act on ([section 7](#7-indirect-prompt-injection)) | T4 | AS13 | T, E | Callers cannot send free-form prompts; length limits; data-URI rejection on `media-processing` captions and transcripts (not on OCR or direct `index_chunk` inputs) | C4 tool restrictions, human approval for destructive actions; C5 | **Environment** | **H** |
| AV6 | **Index poisoning**: any caller of `index_chunk` can store arbitrary text under any content identifier; nothing proves a bundle came from media-processing | T2, T5 | AS3 | T, S | Bundle schema validation, accepted-contract list, size limits | C2; C4 (do not give agents `index_chunk` unless needed) | **Environment** | M |
| AV7 | **Tenant and classification spoofing**: `tenant` and `classification` are request parameters. A caller can read another tenant's index, index a confidential video as `public`, or manage another tenant's curation jobs. `get_index_state` applies no classification filter (metadata oracle), and `media-curation`'s `get_curation_job`/`cancel_curation_job` accept no `tenant` parameter | T2, T5 | AS2, AS3 | S, I, T | Tenant-scoped database keys; fail-closed classification filter on `search` and `retrieve_evidence` | Authenticating gateway (C3) — cannot scope `media-curation` job reads/cancels by `tenant`; one deployment per tenant | **Environment** | M |
| AV8 | **Resource exhaustion by an allowed caller**: `media-curation` accepts `interval_ns=1`/`keyframe_window_ns=1` or unknown-duration inputs that allocate billions of windows in RAM and crash-loop on lease expiry (persistent poison-pill DoS) and has no body limit or queue cap; `video-curation-search`'s `/health` opens an unpooled Postgres connection per request (`max_connections` DoS across shared Postgres), and `reindex`/`index_chunk` lack whole-tool timeouts; `media-processing`'s `list_workspace_inputs` is ungated, `mp4_timestamps` rewrites clips in RAM (~3× size), and `detect_video_events`/`track_objects` skip envelope checks | T2, T5 | AS1, AS2, AS3 | D | 4 MiB MCP body limit (`AS1`, `AS3`); per-tool timeouts (`AS1` except listing); three capacity gates (`AS1` except listing); count limits; DB statement timeout | C2, C4; disk and memory monitoring; artifact clean-up | Both | M |
| AV9 | **pgAdmin to database superuser**: anyone who reaches port 5050 controls every database, including LiteLLM's keys and the search index | T2, T3 | AS11 | E, I, T | Loopback binding; optional component; the installer warns | Do not install it on shared hosts, or enable its login; C2 | **Environment** | **H** (if installed) |
| AV10 | **Langflow code execution**: with auto-login, anyone who reaches port 7860 can run arbitrary Python in the host's network namespace and reach every loopback service | T2, T3 | AS10 | E | Loopback binding; optional component | Enable its login, or do not install it; C2 | **Environment** | **H** (if installed) |
| AV11 | **Control-plane misuse**: the control plane has no login, runs Vite's dev-grade preview server, and holds the LiteLLM key (and in the Kubernetes profile, cluster credentials). Its proxy allows only fixed read requests, so the main risk is information disclosure and the power of the credentials you give it | T2, T3 | AS9 | I, E | GET-only proxy with path allowlists; key never sent to the browser | C2; a dedicated read-only kubeconfig; a restricted LiteLLM key; authenticating TLS reverse proxy if exposed | Both | M |
| AV12 | **Secret theft or misuse**: the installer gives the single LiteLLM master key to `media-processing`, `video-curation-search`, `media-curation` (via shared `mcp-servers/.env`) and the control plane, and `deploy.sh` writes `postgres/init.sql` world-readable (`0644`) with all database passwords. Traffic is plain HTTP inside Docker networks and port 4000 is reachable from the network | T1, T2; or after AV4 | AS4, AS16 | I, E | Most secret files mode `0600`; key kept server-side in control plane | C1, C2; `chmod 600` `postgres/init.sql`; scoped LiteLLM virtual keys; encrypted disks and backups | Both | M |
| AV13 | **Supply-chain compromise**: a tampered toolkit, container image, model, or installer script. Two Qwen models run with `trust-remote-code`. Three default `media-processing` models (`dlstreamer_samples`) run an upstream download script in a networked container without an HTTPS allowlist before SHA-256 verification. `installation.sh` downloads `yq` without checksum verification and pipes `uv`/`get.docker.com` scripts to `sh` | T6 | AS15 | T, E | Toolkit pinned to a revision; offline hash-locked wheels and digest-pinned base image for `media-processing`; hash-verified online PyPI installs for other Python services; SHA-256 verified `media-processing` models (HTTPS allowlist for direct/derived profiles) | C6 review and mirror images and models; pre-install Docker/`yq`/`uv`; choose models without remote code | Both | M |
| AV14 | **Kubernetes exposure and cluster-setup script risks**: the `media-processing` chart defaults to NodePort 30822 on every node; `video-curation-search`'s chart leaves `automountServiceAccountToken` enabled; `media-processing/deploy.sh --install-cluster` pipes `get-helm-3`/`get.k3s.io` into `sudo sh` and sets `--write-kubeconfig-mode 644` (world-readable cluster-admin kubeconfig) | T1, T2 | AS17 | S, I, D, E | Hardened pod `securityContext`; `media-processing` disables service-account token mount | C3 `ClusterIP`, authenticating ingress, NetworkPolicy, TLS; disable SA token mount on search; `chmod 600` k3s kubeconfig or install k3s/Helm manually | **Environment** | **H** (if deployed) |
| AV15 | **Information disclosure through diagnostics, logs and retention**: `media-curation`'s `/health` returns raw database error text; `video-curation-search`'s `index_chunk`, FastMCP (`mask_error_details=False`) on `AS2`/`AS3`, and three `media-processing` tools leak raw backend or path errors; `deploy.sh` and `acquisition/containers.py` print proxy URLs unmasked; search traces keep query text and job/audit rows are never purged | T2 | AS1, AS2, AS3 | I | `video-curation-search`'s `/health` sanitizes DB errors (`"database unreachable"`); trace purge command | C2; set a retention period and schedule the purge; avoid credentials in proxy URLs | **Environment** | L |
| AV16 | **Redis exposure**: published on all interfaces with protected mode off; password guessing, cache tampering | T1 | AS7 | T, I, D | ACL with a generated password | C1 firewall | Both | M |
| AV17 | **Database connection-string injection**: `video-curation-search`'s `pg_dsn()` inserts `host`, `dbname`, `user` and `password` into its libpq connection string without quoting | Misconfiguration | AS3 | T | Generated passwords contain no spaces, quotes or backslashes (`media-curation` uses `make_conninfo`) | Use generated passwords, or ones without spaces, single quotes or backslashes | Both | L |
| AV18 | **Shared database identity and runtime DDL**: `media-curation` and `video-curation-search` share `agentuser` (and `media-processing` also holds `POSTGRES_PASSWORD` via `mcp-servers/.env`), so compromising any of the three gives write access to the whole index; `media-curation` also executes schema DDL on startup | After compromise | AS8 | E, T | Parameterised SQL; `statement_timeout` on both (`lock_timeout` on `video-curation-search` only) | Separate roles with minimal grants, if your policy requires | Both | L |
| AV19 | **Host takeover through the operator account**: the installer adds the user to the `docker` group (root-equivalent), writes a systemd drop-in and restarts Docker | T2, T6 | AS15, AS16 | E | Runs as a normal user; `sudo` asks for consent | Limit who may run the installer and who is in the `docker` group | **Environment** | L |

## 10. Built-in security controls

The software provides the following controls. Keep them in place: do not edit the compose files or charts in ways
that remove them.

- **Container hardening.** Every MCP service, the control plane, and the standalone (disabled-by-default)
  `pgvector-db` drop all Linux capabilities, cannot gain privileges, run with a read-only root file system and a
  size-limited `tmpfs`, and run as non-root users. The `media-processing` and `video-curation-search` Helm charts
  set the same through `securityContext` (`media-processing` also sets `automountServiceAccountToken: false`;
  `media-curation` has no Helm chart). Note that the toolkit's `agentic-postgres` (used by `installation.sh`),
  `redis`, `litellm`, `vllm-*`, `florence2-base`, `langflow`, `pgadmin` and the control plane's `edge` nginx do not
  carry all of those restrictions.
- **Loopback-only binding** of the MCP servers, PostgreSQL, the control plane, Langflow and pgAdmin.
- **Workspace confinement in media-processing.**
  - Only `workspace://inputs/...` sources are accepted; remote URLs, dot segments and symlinks are refused.
  - Media tools open files component by component without following links, verify a regular file under the size
    limit (2 GiB by default), copy to a private read-only snapshot, and check the snapshot against the mandatory
    caller-supplied SHA-256. (`list_workspace_inputs` skips `O_NOFOLLOW` and the 2 GiB cap.)
  - Artifacts are written exclusively, without following links, under names derived from hashes (published mode
    `0644` so sibling containers can read them).
- **DNS-rebinding protection** on `media-processing`'s `/mcp` endpoint: an exact `host:port` allowlist (defaulting
  to loopback plus the container's own hostname) and no allowed browser origins by default. (`/health`,
  `media-curation` and `video-curation-search` do not enforce Host or Origin checks.)
- **No free-form prompts.** Callers pick a prompt by name; they cannot send their own prompt text to the models.
- **Bounded requests and results.** Validated arguments and count/length/time limits across all three MCP servers;
  4 MiB MCP body limit on `media-processing` and `video-curation-search`; per-tool timeouts and three separate
  refuse-not-queue capacity gates on `media-processing` (all except `list_workspace_inputs`); data-URI rejection on
  `media-processing` captions and transcripts; WebVTT subtitle escaping.
- **Database safety.** Parameterised SQL for all user-supplied values; tenant-scoped keys; schema checksum verified
  at every `media-curation` startup and by Compose's one-shot init container (or K8s `deploy.sh`) for
  `video-curation-search`; transactional, audited deletion; every search read audited (`read_audit` / `search_trace`).
- **Verified dependencies.** `media-processing` installs Python packages from an offline hash-locked wheelhouse
  with no network access during build on a digest-pinned DL Streamer base image. `media-curation`,
  `video-curation-search` and `florence2` install hash-verified Python packages from PyPI during build.
  `media-processing` models are verified by SHA-256 before publishing and on every load (direct and derived profiles
  also enforce an HTTPS host allowlist; the three `dlstreamer_samples` profiles run an upstream export script in a
  networked container before SHA-256 verification).
- **Secret handling.** Secrets are generated at install time and most files are stored with mode `0600` (exceptions
  such as `postgres/init.sql` and `imf-proxy.conf` are listed in [security.md](security.md#4-secrets)). The control
  plane adds the LiteLLM key on the server side; it never reaches the browser, and the browser configuration is
  built from an explicit allowlist.
- **Read-only control-plane proxy.** GET and HEAD only, normalised paths, fixed path allowlists per service,
  trimmed Kubernetes responses, and a list-only ClusterRole manifest for the Kubernetes profile.

## 11. Known limitations

These are properties of this release that you cannot change through configuration alone. Each has a compensating
control in [security.md](security.md).

| Limitation | Effect | Compensating control |
|---|---|---|
| The MCP servers have no authentication or authorisation | Anyone who reaches them can use every tool, under one fixed identity | Single-tenant host and SSH tunnels; in Kubernetes, an authenticating gateway |
| `media-curation` and `video-curation-search` have no Host or Origin checks | Vulnerable to DNS rebinding if a browser shares loopback or SSH-forwarded ports | Single-tenant host; avoid forwarding MCP ports to machines with browsers |
| Tenant and classification are caller-supplied; `get_index_state` skips classification filtering; `media-curation` job read/cancel accept no `tenant` | Isolation between tenants/classifications is not enforced against a dishonest caller, and a gateway cannot scope curation job reads/cancels by `tenant` | Trusted clients only, or one deployment per tenant |
| All three MCP containers share `mcp-servers/.env` and join `agentic-net` | Compromising `media-processing` exposes `POSTGRES_PASSWORD`, `LITELLM_API_KEY` and direct unauthenticated model ports | Trusted media intake (C5); keep host patched; firewall model ports |
| vLLM and Florence-2 have no authentication and listen on all interfaces | Anyone on the network can use the models directly | Host firewall |
| Florence-2 downloads image URLs from requests without size or redirect caps | Server-side request forgery and memory exhaustion from inside the model network | Host firewall; outbound filtering; use another VLM where possible |
| The LiteLLM master key is used by every component, and `postgres/init.sql` is written `0644` | One leaked copy gives full gateway or database control | Restricted virtual keys; `chmod 600` secret files including `init.sql`; protect backups |
| Model and OCR output is not marked as untrusted | Prompt injection through media content (captions, transcripts, OCR) | Agent tool restrictions and human approval |
| Control plane serves HTTP with `vite preview` (dev-grade server) and no login | Not hardened for direct network exposure | Keep on loopback with SSH tunnels, or place behind an authenticating TLS reverse proxy |
| Traffic between components is plain HTTP | Readable by anyone who can capture traffic on the Docker or cluster network | Single trusted host; TLS at your gateway in Kubernetes |
| Nothing is deleted automatically | Traces, audits, job rows and artifacts accumulate | Retention policy and scheduled clean-up |
| Most container images use version tags, and models are not pinned to a revision | A changed upstream image or model is picked up on the next install | Internal mirror; review before re-installing |

## 12. Environment assumptions

The stack is secure only while these hold. Each is a control **you** provide; [security.md](security.md) explains
how.

1. **The host is single-tenant**: no untrusted user or process runs on it, because loopback is the access boundary
   for the MCP servers and management UIs (C2).
2. **A firewall blocks ports 2080-2089, 4000 and 6379** from other machines, or the host is not on a shared network
   (C1).
3. **Remote access uses SSH tunnels** only, and nothing is published beyond loopback (C2).
4. **MCP clients are trusted** to pass honest tenant and classification values; in Kubernetes, an authenticating
   gateway sits in front of the MCP servers (C3).
5. **Agents treat search results and captions as untrusted data**, and destructive tools need human approval (C4).
6. **Media placed in `inputs/` comes from sources you control** (C5).
7. **Images and models are reviewed** before they are installed or upgraded, and models that need
   `trust-remote-code` are accepted deliberately (C6).
8. **Secret files are protected**: the host disk and backups are encrypted, and the files are never copied into
   version control or shared locations.
