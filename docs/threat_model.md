# Threat model

This document describes:

- what the stack is built from;
- which assets and security objectives it protects;
- which adversaries and trust domains it spans;
- where it can be attacked, and how;
- which protections the software provides against those attacks.

The model covers the single-host stack that [`installation.sh`](../installation.sh) deploys (see
[installation.md](installation.md)), and the optional Kubernetes deployment of `media-processing` and
`video-curation-search` through their Helm charts (`media-curation` currently has no Helm chart). It describes this
release; review it again when you upgrade, add components or change how the stack is reached.

**Out of scope.** The following are not analysed here. They are controls **your environment** provides;
[security.md](security.md) explains how, and [section 13](#13-environment-assumptions) lists them as assumptions:

- local users and processes on the deployment host (`ADV1`), and insiders with access to it (`ADV6` on the host):
  the host must be single-tenant;
- MCP clients and operators misusing the tools they are given (`ADV2` as a client): the stack has no authorization
  model, so which clients may connect, and with which tools, is decided outside it;
- network exposure of the third-party Enterprise Agent Toolkit services (vLLM, LiteLLM, Redis), which the toolkit
  publishes on all interfaces;
- the optional evaluation tools Langflow and pgAdmin;
- Kubernetes cluster installation and hardening, including `deploy.sh --install-cluster`;
- retention and deletion schedules for stored data.

## Contents

1. [System overview](#1-system-overview)
2. [Shared responsibility](#2-shared-responsibility)
3. [Assets](#3-assets)
4. [Security objectives](#4-security-objectives)
5. [Adversaries](#5-adversaries)
6. [Trust domains](#6-trust-domains)
7. [Architecture diagram: trust domains, attack surfaces and attack vectors](#7-architecture-diagram)
8. [Indirect prompt injection](#8-indirect-prompt-injection)
9. [Attack surfaces](#9-attack-surfaces)
10. [Attack vectors and threats](#10-attack-vectors-and-threats)
11. [Built-in security controls](#11-built-in-security-controls)
12. [Known limitations](#12-known-limitations)
13. [Environment assumptions](#13-environment-assumptions)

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
| Florence-2 server | Lightweight vision-language model | `127.0.0.1:2089` | **None** |
| Redis | LiteLLM cache | **all interfaces**, port 6379 | Password |
| Control plane | Web dashboard with platform status (served by Vite's dev-grade preview server); reads LiteLLM, MCP health and (optionally) Kubernetes | `127.0.0.1:8080` (host network) | **None** |
| Langflow (optional, out of scope) | Visual agent-flow builder | `127.0.0.1:7860` (host network) | **None** (auto-login) |
| pgAdmin (optional, out of scope) | Database administration with a saved Postgres superuser login | `127.0.0.1:5050` (host network) | **None** |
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
them. The table shows who is responsible for each protection; the last column points to the steps in
[security.md](security.md).

| Protection | Software | Your environment | How |
|---|---|---|---|
| Who can reach vLLM (2080-2088), LiteLLM (4000) and Redis (6379) from the network | The toolkit binds them to all interfaces | **Host or network firewall** | [§3](security.md#3-network-exposure) |
| Who can call the MCP servers and open the management UIs | Loopback binding; Host and Origin checks against web pages | **Single-tenant host**, OS account control, SSH tunnels | [§1](security.md#1-choose-and-prepare-the-host), [§3](security.md#3-network-exposure) |
| Authentication of MCP clients, tenant and classification enforcement | Not provided | **Authenticating gateway**, trusted clients only | [§6](security.md#6-ai-agents-and-mcp-clients), [§9](security.md#9-kubernetes-deployments) |
| What an AI agent does with search results, captions and OCR text | Bounds lengths; rejects embedded data URIs in `media-processing` captions and transcripts | **Agent configuration**: tool restrictions, human approval | [§6](security.md#6-ai-agents-and-mcp-clients); [section 8](#8-indirect-prompt-injection) |
| Which media enters the workspace | Confines paths, verifies SHA-256, refuses symlinks and remote URLs | **Media intake process**, workspace permissions | [§7](security.md#7-media-and-data) |
| Confidentiality of secrets on disk | Generates them; stores them with mode `0600` | **Host access control**, encrypted disks and backups | [§4](security.md#4-secrets) |
| Integrity of downloaded images and models | Pinning and hash verification where listed in [section 11](#11-built-in-security-controls) | **Model and image selection**, internal mirrors, upgrade review | [§8](security.md#8-models-and-container-images) |
| Data retention | Provides `delete_content` and a trace purge command | **Retention policy and schedule** | [§7](security.md#retention-and-deletion) |
| Kubernetes exposure | `ClusterIP` services, hardened pods, no service-account token | **Cluster installation, gateway, NetworkPolicy, TLS, seccomp** | [§9](security.md#9-kubernetes-deployments) |
| Transport encryption | Plain HTTP between components | **Host and network isolation**; TLS at your gateway | [§3](security.md#3-network-exposure), [§9](security.md#9-kubernetes-deployments) |

[Section 10](#10-attack-vectors-and-threats) rates whether each attack vector depends on the **Software**, your
**Environment**, or **Both**.

## 3. Assets

| ID | Asset | Who should have access: processes, systems, users |
|---|---|---|
| A1 | Source media in the workspace (`inputs/`) | `media-processing` (read); trusted media contributors and operators (write) |
| A2 | Derived data: artifacts, captions, transcripts, detections, embeddings | MCP servers and PostgreSQL (read/write); model services (transient inference); authorized MCP clients/agents (read) |
| A3 | Search index integrity | `video-curation-search` and `media-curation` (write); operators (delete/reindex); authorized MCP clients/agents (read) |
| A4 | Search traces and read audits | `video-curation-search` and PostgreSQL (write/purge); operators and auditors (read) |
| A5 | LiteLLM master key | LiteLLM gateway and operators only (services should use scoped virtual keys) |
| A6 | PostgreSQL credentials (`postgres` superuser, `agentuser`) and data | PostgreSQL and operators (superuser); `media-curation` and `video-curation-search` (`agentuser`); LiteLLM (its own DB role) |
| A7 | Other secrets: Hugging Face token, Redis password, proxy credentials | Installer and model servers (HF token); LiteLLM and Redis (Redis password); Docker/installer (proxy); operators |
| A8 | Model weights and model profiles | Installer and operators (write/verify); `media-processing`, vLLM, and Florence-2 (read) |
| A9 | Compute capacity (CPU, about 250 GB RAM) | Stack containers and host OS; authorized operators and trusted MCP clients (within limits) |
| A10 | The host: Docker daemon and the operator account | Dedicated host administrators/operators only (`docker` group and OS accounts) |
| A11 | Kubernetes credentials used by the control plane (Kubernetes profile) | Control plane backend process (list-only kubeconfig) and cluster administrators |

## 4. Security objectives

| ID | Security objective | Description | Protected assets |
|---|---|---|---|
| SO1 | Media and derived-data confidentiality | Prevent unauthorized read access or unintended disclosure of source media, derived artifacts, captions, transcripts, embeddings, and query/audit records at rest and in transit | A1, A2, A4, A6 |
| SO2 | Index, pipeline, and agent integrity | Prevent unauthorized modification or poisoning of indexed media, derived data, and model outputs, and prevent untrusted media content from hijacking AI agent tool actions | A1, A2, A3, A8 |
| SO3 | Credential and secret protection | Protect API keys, database credentials, Redis/proxy/Hugging Face tokens, and Kubernetes credentials from disclosure, excessive privilege scope, and misuse | A5, A6, A7, A11 |
| SO4 | Service access control and isolation | Restrict access to model endpoints, MCP servers, databases, management UIs, and Kubernetes services to authorized local operators, trusted MCP clients, and permitted network peers | A2, A3, A5, A6, A9, A11 |
| SO5 | Supply-chain and model integrity | Verify the authenticity and integrity of container images, Python/system packages, toolkit revisions, installer scripts, and model weights/profiles before use | A8, A10 |
| SO6 | Host and container containment | Prevent malicious media inputs, compromised containers, or installation workflows from escalating to host OS or `docker`-group takeover | A1, A6, A10 |
| SO7 | Service availability and resource bounds | Protect CPU, memory, storage, and database connection capacity from exhaustion or persistent denial of service | A9 |
| SO8 | Accountability and data lifecycle control | Maintain accurate audit records for indexing, deletion, and search reads while enabling controlled retention and deletion of sensitive traces, jobs, and artifacts | A2, A4, A6 |

## 5. Adversaries

The table lists the standard adversary classes evaluated for this stack, whether each class is in scope for this
threat model, and the corresponding system persona in a Media AI Framework deployment.

| ID | Adversary | Is in scope | System persona |
|---|---|---|---|
| ADV1 | Unprivileged Software Adversary - Malware | No | A non-operator OS user account or co-located low-privilege process running on the deployment host without stack operator or `docker`-group privileges |
| ADV2 | Authorized Software Adversary | Yes | **In scope:** an authorized media contributor whose files reach workspace `inputs/`. **Out of scope:** an MCP client, agent or limited operator misusing the MCP tools or management UIs it is allowed to reach |
| ADV3 | Machine Learning Adversary | Yes | A malicious media content author or adversarial ML client whose media content (visible frame text, spoken audio) or inputs target the stack's VLM, ASR, OCR, detection, embedding, or reranking models |
| ADV4 | System Software Adversary | No | A host root administrator, `docker`-group member, or hypervisor/virtualization administrator with full OS-level control of the host |
| ADV5 | Network Adversary | Yes | A remote host or attacker on a shared LAN, flat lab network, cloud VPC, or external network, including a malicious web page opened in a browser on the host or on a workstation with forwarded ports |
| ADV6 | Malicious Employee | Yes | **In scope:** a malicious or compromised upstream supplier or maintainer with write access to the Enterprise Agent Toolkit, container registries, model repositories, package feeds or installer download scripts, or a malicious contributor to this repository. **Out of scope:** an insider with access to the deployment host |
| ADV7 | Software Side-Channel/Covert-Channel Adversary | No | A co-resident tenant or network observer on shared hardware or infrastructure measuring microarchitectural, power, cache, or timing side channels |
| ADV8 | Malicious Service Provider | No | An untrusted cloud, colocation, or infrastructure hosting provider operating the underlying server, VM, or Kubernetes cluster |
| ADV9 | Startup Code/SMM Software Adversary | No | An untrusted platform firmware, BIOS/UEFI bootloader, or System Management Mode owner on the host machine |
| ADV10 | Simple Hardware Adversary | No | An unspecialized individual with physical access to the host server, storage media, expansion slots, or debug ports |
| ADV11 | Skilled Hardware Adversary | No | A technically equipped attacker with physical access to the host server and specialized probing, bus-tampering, or fault-injection hardware |
| ADV12 | Hardware Reverse Engineer Adversary | No | A laboratory-equipped specialist with physical access to the host's silicon components and reverse-engineering instrumentation |
| ADV13 | Authorized Adversary | No | A malicious insider at a hardware design, validation, or manufacturing facility with privileged hardware engineering and DFx access |

Why some adversaries are out of scope:

- **`ADV1`.** The MCP servers, the control plane and the optional management tools have no login and trust every
  connection on the host's loopback interface by design. The stack is meant for a single-tenant host, where every
  local user and process belongs to its administrators ([assumption 1](#13-environment-assumptions)). Secret files
  are still written with mode `0600` as defense in depth, but this model does not claim protection against local
  users.
- **`ADV2` as an MCP client.** The stack has no authorization model to break: every client that reaches a server may
  call every tool, under one identity, and chooses its own tenant and classification. Deciding which clients may
  connect and which tools each agent gets is the environment's job ([assumptions 4 and 5](#13-environment-assumptions)).
  `ADV2` stays in scope as the source of media files, which the software must parse safely (`AV2`).
- **`ADV6` as an insider on the host.** Someone with access to the deployment host is the operator (`TD2`, fully
  trusted) or a System Software Adversary (`ADV4`); controlling who that is belongs to the environment
  ([assumption 1](#13-environment-assumptions)). `ADV6` stays in scope for the supply chain (`AV7`): the software
  cannot control what suppliers or contributors do, but it pins and verifies what it downloads, and changes to this
  repository carry a DCO sign-off, are assigned to their CODEOWNERS for review, and run the CI lint, Trivy and test
  checks.
- **`ADV4`, `ADV7`–`ADV13`** are outside the scope of this software stack and rely on host OS isolation, physical
  security, and infrastructure controls.

## 6. Trust domains

A trust domain is a set of components that share one level of trust and one set of controls. Data or calls that
cross from one domain to another cross a **trust boundary**, and that is where checks must happen. The last
column shows who secures each domain.

| ID | Trust domain | Members | Trust level | Secured by |
|---|---|---|---|---|
| TD0 | Internet and suppliers | Hugging Face, container registries, GitHub, PyPI, npm, astral.sh, get.docker.com, storage.openvinotoolkit.org | Untrusted; content pinned or verified where possible | Software (pinning, hashes) and Environment (mirrors, review) |
| TD1 | Shared network | Other machines on the LAN or VPC, and web pages loaded in browsers | Untrusted | Software (Host and Origin checks) and **Environment** (firewall, segmentation) |
| TD2 | Operator | Whoever runs `installation.sh`, with `sudo` and `docker` group membership | Fully trusted (root-equivalent) | **Environment** (account control) |
| TD3 | Local host, loopback | Local users and processes that can reach `127.0.0.1` | **Trusted by assumption**: the host is single-tenant (`ADV1` is out of scope) | **Environment** (single-tenant host) |
| TD4 | AI agent / MCP client | Agent runtimes, Langflow flows, IDE assistants | Semi-trusted: may call tools, but its intent can be hijacked | **Environment** (agent configuration) |
| TD5 | Management UIs | Control plane; optional Langflow and pgAdmin (host network namespace) | Privileged, no login of their own | Software (read-only proxy) and **Environment** (loopback, SSH tunnels) |
| TD6 | MCP services (`mcp-net` + `agentic-net`) | media-processing, media-curation, video-curation-search (all three share `mcp-servers/.env` and join `agentic-net` in the single-host install) | Trusted code; validates inputs from TD4 | Software |
| TD7 | Model serving (`agentic-net`) | LiteLLM, vLLM, Florence-2, Redis | Trusted code running third-party weights; its output is untrusted text | Software and **Environment** (firewall) |
| TD8 | Data at rest | PostgreSQL, workspace, model cache, `.env` files and toolkit vault | Most sensitive | Software (file modes) and **Environment** (host access, encryption, backups) |
| TD9 | Untrusted media content | The bytes of every input file, including text and speech inside it | **Untrusted** | Software (confinement, verification) and **Environment** (intake) |
| TD10 | Kubernetes cluster (optional) | API server, Helm-deployed MCP servers, cluster backing services | Depends on cluster RBAC and network policy | **Environment** |

## 7. Architecture diagram

<!-- Both diagrams are generated by images/diagrams.py; edit the script, run it, and commit the
     script with the SVG files. -->

![Media AI Framework trust domains, attack surfaces and attack vectors](images/threat_model_architecture.svg)

### Trust boundaries

| Boundary | Crossing | Built-in control | Depends on your environment |
|---|---|---|---|
| TD1 to TD7 | Network to model ports | Florence-2 bound to loopback; LiteLLM master key on port 4000; Redis password | Host/network firewall for the toolkit's vLLM (no authentication), LiteLLM and Redis ports |
| TD1 to TD5, TD6 | Web page in a browser to loopback services (DNS rebinding) | Host and Origin allowlists on all three MCP servers; Vite's Host check on the control plane | Do not expose the control plane through the `edge` profile or a reverse proxy without authentication |
| TD3 to TD5, TD6, TD8 | Local process to loopback services | Loopback binding | Single-tenant host: local users and processes are trusted |
| TD4 to TD6 | Agent tool calls | Validated arguments, count and time limits (varies by server) | Trusted clients / authenticating gateway: no client authentication; caller chooses tenant and classification |
| TD7 to TD4 | Model and OCR output into agent context | Length limits, subtitle escaping; data-URI rejection on `media-processing` captions and transcripts | Agent tool policy and human approval: output (including OCR text) is not marked untrusted; the agent must be configured to treat it as data |
| TD9 to TD6 | Media bytes into the parsers | Path confinement, SHA-256 verification, symlink refusal, size limit, unprivileged read-only container | Trusted media intake: any file in `inputs/` is parsed by complex native code |
| TD0 to TD2, TD8 | Code, images and weights into the host | Toolkit pinned to a revision; offline hash-locked wheels and digest-pinned base image for `media-processing`; hash-verified PyPI installs for other Python services; SHA-256 checks on `media-processing` models and on `yq` | Image and model review / mirrors: other images use version tags; three default `media-processing` models download via a container script before SHA-256 checks; installer pipes `uv`/`get.docker.com` scripts; model weights are not pinned to a revision |
| Outside to TD10 | Network to Kubernetes services | `ClusterIP` services; hardened pod `securityContext`; no service-account token | Cluster hardening: authenticating ingress, NetworkPolicy, TLS |

## 8. Indirect prompt injection

The risk most specific to this system is that **media content becomes agent instructions**. Text shown in a frame
or spoken in the audio becomes a caption, an OCR result (`run_frame_ocr`) or a transcript. Captions and transcripts
are indexed and later returned to an agent, while OCR results (and untrusted input filenames via
`get_curation_job`) return directly to the caller, which cannot tell them apart from trusted data. The software
limits the size and shape of this text but cannot judge its intent, so the decisive control is how **you** configure
the agent.

![Indirect prompt injection: from text in a video to an AI agent](images/threat_model_prompt_injection.svg)

## 9. Attack surfaces

"Tests" summarises what should be tested to verify the controls on each surface.

| ID | Surface | Domain | Exposure | Tests |
|---|---|---|---|---|
| AS1 | media-processing MCP endpoint (`/mcp`, `/health`) | TD6 | `127.0.0.1:8765` | Loopback binding; `Host`/`Origin` rejection on `/mcp`; 4 MiB body limit, timeouts, capacity gates, and input validation |
| AS2 | media-curation MCP endpoint (`/mcp`, `/health`) | TD6 | `127.0.0.1:8766` | Loopback binding; `Host`/`Origin` checks on all routes; input/window-bound validation, masked errors, and schema checksum check |
| AS3 | video-curation-search MCP endpoint (`/mcp`, `/health`), including `index_chunk`, `delete_content`, `reindex`, `create_text_embedding` | TD6 | `127.0.0.1:8000` | Loopback binding; `Host`/`Origin` checks on all routes; 4 MiB body limit, SQL injection, DB timeouts, classification filtering, and audit logging |
| AS4 | Control plane, including its read-only proxy to LiteLLM and the Kubernetes API | TD5 | `127.0.0.1:8080` | Loopback binding and `Host` check; GET/HEAD-only and allowlisted proxy paths (no traversal); LiteLLM key absent from browser; list-only K8s RBAC |
| AS5 | Media parsers: GStreamer demuxers and decoders, MP4 and WAV header parsing | TD6 | Any file in `inputs/` | Malformed/corrupt/oversized MP4, WAV, and video fuzzing; SHA-256 check, size cap, and container hardening (non-root, read-only rootfs, no caps) |
| AS6 | Model and OCR output returned in tool and search results | TD7 to TD4 | Every caption, transcript, OCR text and search hit | Length limits, WebVTT escaping, and data-URI rejection; prompt-injection tests verifying adversarial text/speech cannot trigger unintended agent actions |
| AS7 | Workspace (`inputs/`, `artifacts/`) | TD8 | Host directory mounted into media-processing | Path-traversal and symlink refusal (`inputs/` and `artifacts/`), exclusive artifact writes, host directory permissions (`0750`), and disk-usage limits |
| AS8 | Installation-time downloads: toolkit, container images, model weights, packages, installer scripts | TD0 | Every install and re-install | Toolkit commit-pin check, hash-locked wheel/package and `yq` SHA-256 verification, model SHA-256 verification (`verify-models`), and Trivy scans |
| AS9 | Secrets on disk and in container environments (shared `mcp-servers/.env`) | TD8 | Configuration files on disk | Mode `0600` on all secret files (including `postgres/init.sql` and `imf-proxy.conf`); no secrets in logs, errors, or browser output; scoped LiteLLM virtual keys |

## 10. Attack vectors and threats

Risk = likelihood × impact for the **default single-host install**, rated High (H), Medium (M) or Low (L), assuming
the environment controls of [section 13](#13-environment-assumptions) that put adversaries out of scope. Each entry
in **Attack method** maps concrete attack techniques to STRIDE categories: **S** (Spoofing), **T** (Tampering),
**R** (Repudiation), **I** (Information disclosure), **D** (Denial of service), and **E** (Elevation of privilege).

| ID | Attack vector | Adversary | Surface | Attack method | Built-in controls | Environment controls | Depends on | Risk |
|---|---|---|---|---|---|---|---|---|
| AV1 | DNS rebinding against loopback services | ADV5 | AS1, AS2, AS3, AS4 | S: a web page in a browser on the host, or on a workstation with forwarded ports, rebinding its domain to `127.0.0.1` to call the unauthenticated MCP servers or the control plane; T: invoking indexing and deletion tools to alter the search index; I: invoking search and media-processing tools to read indexed content or workspace data; D: invoking expensive tools to consume host resources | Host allowlist and no allowed browser origins by default on all three MCP servers (every route on `media-curation` and `video-curation-search`, `/mcp` on `media-processing`); Vite's Host check on the control plane | Keep the allowlists narrow; do not publish the control plane through the `edge` profile, which rewrites `Host` | Software | L |
| AV2 | Malicious media file | ADV2 | AS5, AS7 | E: exploiting a demuxer or decoder bug to gain code execution inside `media-processing`, then using what that container can reach (`AV6`) | Workspace confinement, SHA-256 check, non-root user, read-only root file system, all capabilities dropped, no privilege escalation | Trusted media intake; patch the host; seccomp in Kubernetes | Both | M |
| AV3 | Indirect prompt injection | ADV3 | AS6 | T: planting instructions in visible frame text (captions or `run_frame_ocr`) or spoken audio that are indexed or returned verbatim to callers; E: hijacking an AI agent's control flow so it executes unintended or destructive actions ([section 8](#8-indirect-prompt-injection)) | Callers cannot send free-form prompts; length limits; data-URI rejection on `media-processing` captions and transcripts (not on OCR or direct `index_chunk` inputs) | Agent tool restrictions and human approval for destructive actions; trusted media intake | **Environment** | **H** |
| AV4 | Resource exhaustion through a hijacked agent | ADV3 (through AV3) | AS1, AS2, AS3 | D: passing `interval_ns=1`/`keyframe_window_ns=1` or unknown-duration inputs to `media-curation` to allocate billions of windows in RAM and crash-loop on lease expiry (persistent poison-pill DoS; no queue cap); running unbounded `reindex`/`index_chunk` calls; abusing ungated `list_workspace_inputs`, ~3× RAM clip rewrites in `mp4_timestamps`, and unchecked `detect_video_events`/`track_objects` envelopes | 4 MiB MCP body limit (`AS1`, `AS3`); per-tool timeouts (`AS1` except listing); three capacity gates (`AS1` except listing); count limits; DB statement timeout | Agent tool policy; disk and memory monitoring; artifact clean-up | Both | M |
| AV5 | Control-plane misuse | ADV5 | AS4 | I: reading LiteLLM status, model inventory, and Kubernetes cluster metadata through the unauthenticated control plane when it is reached through a forwarded port, the `edge` profile or a reverse proxy; E: abusing overly broad LiteLLM or kubeconfig credentials supplied to the control plane | GET-only proxy with path allowlists; trimmed Kubernetes responses; key never sent to the browser | Dedicated read-only kubeconfig; restricted LiteLLM key; authenticating TLS reverse proxy if exposed | Both | M |
| AV6 | Secret theft after a container compromise | After AV2 | AS9 | I: reading `POSTGRES_PASSWORD` and the LiteLLM keys from the shared `mcp-servers/.env` inside any MCP container, and reaching vLLM directly on `agentic-net`; E: reusing the LiteLLM master key or database passwords for full gateway or database control; T: modifying `agentdb` with the shared `agentuser` credentials | Secret files mode `0600`, including the toolkit's `postgres/init.sql`; key kept server-side in the control plane; parameterised SQL | Scoped LiteLLM virtual keys; encrypted disks and backups | Both | M |
| AV7 | Supply-chain compromise | ADV6 | AS8 | T: tampering with upstream toolkit code, version-tagged container images, unpinned model weights, or piped `uv`/`get.docker.com`/`dlstreamer_samples` download scripts; E: gaining code execution via unverified installer scripts, compromised upstream download scripts, or models that need `trust-remote-code` | Toolkit pinned to a revision; offline hash-locked wheels and digest-pinned base image for `media-processing`; hash-verified online PyPI installs for other Python services; SHA-256 verified `media-processing` models (HTTPS allowlist for direct/derived profiles); SHA-256 verified `yq` | Review and mirror images and models; pre-install Docker and `uv`; choose models without remote code | Both | M |

## 11. Built-in security controls

The software provides the following controls. Keep them in place: do not edit the compose files or charts in ways
that remove them.

- **Container hardening.** Every MCP service, the control plane, and the standalone (disabled-by-default)
  `pgvector-db` drop all Linux capabilities, cannot gain privileges, run with a read-only root file system and a
  size-limited `tmpfs`, and run as non-root users. The `media-processing` and `video-curation-search` Helm charts
  set the same through `securityContext` and do not mount a service-account token (`media-curation` has no Helm
  chart). Note that the toolkit's `agentic-postgres` (used by `installation.sh`), `redis`, `litellm`, `vllm-*`,
  `florence2-base`, `langflow`, `pgadmin` and the control plane's `edge` nginx do not carry all of those
  restrictions.
- **Loopback-only binding** of the MCP servers, PostgreSQL, Florence-2, the control plane, Langflow and pgAdmin.
- **Workspace confinement in media-processing.**
  - Only `workspace://inputs/...` sources are accepted; remote URLs, dot segments and symlinks are refused.
  - Media tools open files component by component without following links, verify a regular file under the size
    limit (2 GiB by default), copy to a private read-only snapshot, and check the snapshot against the mandatory
    caller-supplied SHA-256. (`list_workspace_inputs` skips `O_NOFOLLOW` and the 2 GiB cap.)
  - Artifacts are written exclusively, without following links, under names derived from hashes (published mode
    `0644` so sibling containers can read them).
- **DNS-rebinding protection** on all three MCP servers: a Host allowlist (loopback and the container's own hostname
  by default) and no allowed browser origins by default. `media-curation` and `video-curation-search` check every
  route, including `/health`, and match allowed names on any port (`CURATION_MCP_HTTP_ALLOWED_*`,
  `SEARCH_MCP_HTTP_ALLOWED_*`); `media-processing` checks `/mcp` against exact `host:port` entries
  (`MEDIA_MCP_HTTP_ALLOWED_*`). The control plane relies on Vite's default Host check.
- **No free-form prompts.** Callers pick a prompt by name; they cannot send their own prompt text to the models.
- **No URL fetching in Florence-2.** The Florence-2 server accepts images only as `data:` URIs, rejects anything else
  with HTTP 400, and caps the payload size and pixel count before decoding.
- **Bounded requests and results.** Validated arguments and count/length/time limits across all three MCP servers;
  4 MiB MCP body limit on `media-processing` and `video-curation-search`; per-tool timeouts and three separate
  refuse-not-queue capacity gates on `media-processing` (all except `list_workspace_inputs`); data-URI rejection on
  `media-processing` captions and transcripts; WebVTT subtitle escaping.
- **Masked errors.** `media-curation` and `video-curation-search` mask unexpected exceptions in tool results; their
  `/health` and per-bundle `index_chunk` failures return generic reasons, with the detail logged on the server
  only. `media-processing` reports artifact write failures without the file-system path, and its model-export
  helper masks proxy credentials in the commands it prints.
- **Database safety.** Parameterised SQL for all user-supplied values; connection strings built with libpq quoting
  (`make_conninfo`); tenant-scoped keys; schema checksum verified at every `media-curation` startup and by
  Compose's one-shot init container (or K8s `deploy.sh`) for `video-curation-search`; transactional, audited
  deletion; every search read audited (`read_audit` / `search_trace`).
- **Verified dependencies.** `media-processing` installs Python packages from an offline hash-locked wheelhouse
  with no network access during build on a digest-pinned DL Streamer base image. `media-curation`,
  `video-curation-search` and `florence2` install hash-verified Python packages from PyPI during build.
  `media-processing` models are verified by SHA-256 before publishing and on every load (direct and derived profiles
  also enforce an HTTPS host allowlist; the three `dlstreamer_samples` profiles run an upstream export script in a
  networked container before SHA-256 verification). The installer verifies the `yq` binary it downloads by SHA-256.
- **Secret handling.** Secrets are generated at install time and stored with mode `0600`; the installer also
  restricts the toolkit's `postgres/init.sql` (the remaining exception, `imf-proxy.conf`, is listed in
  [security.md](security.md#4-secrets)). The control plane adds the LiteLLM key on the server side; it never
  reaches the browser, and the browser configuration is built from an explicit allowlist.
- **Read-only control-plane proxy.** GET and HEAD only, normalised paths, fixed path allowlists per service,
  trimmed Kubernetes responses, and a list-only ClusterRole manifest for the Kubernetes profile.
- **Kubernetes defaults.** `ClusterIP` services for both charts, no service-account token in the pods, and a
  kubeconfig written with mode `0600` by `media-processing/deploy.sh --install-cluster`.

## 12. Known limitations

These are properties of this release that you cannot change through configuration alone. Each has a compensating
control in [security.md](security.md).

| Limitation | Effect | Compensating control |
|---|---|---|
| The MCP servers have no authentication or authorisation | Anyone who reaches them can use every tool, under one fixed identity (the reason `ADV1`, and `ADV2` as a client, are out of scope) | Single-tenant host and SSH tunnels; in Kubernetes, an authenticating gateway |
| Tenant and classification are caller-supplied; `get_index_state` skips classification filtering; `media-curation` job read/cancel accept no `tenant` | Isolation between tenants/classifications is not enforced against a dishonest caller, and a gateway cannot scope curation job reads/cancels by `tenant` | Trusted clients only, or one deployment per tenant |
| `index_chunk` accepts bundles with no proof that they came from `media-processing` | Any caller allowed to use it can store arbitrary text under any content identifier | Give `index_chunk` only to the agents and services that need it |
| All three MCP containers share `mcp-servers/.env` and join `agentic-net` | Compromising `media-processing` exposes `POSTGRES_PASSWORD`, `LITELLM_API_KEY` and direct unauthenticated model ports | Trusted media intake; keep host patched; restricted LiteLLM keys |
| The toolkit publishes vLLM (no authentication), LiteLLM and Redis on all interfaces | Anyone on the network can use the models directly, bypassing LiteLLM's key, logging and quotas | Host or network firewall |
| The LiteLLM master key is used by every component | One leaked copy gives full gateway control | Restricted virtual keys; protect secret files and backups |
| Model and OCR output is not marked as untrusted | Prompt injection through media content (captions, transcripts, OCR) | Agent tool restrictions and human approval |
| Control plane serves HTTP with `vite preview` (dev-grade server) and no login; the `edge` profile rewrites `Host` | Not hardened for direct network exposure | Keep on loopback with SSH tunnels, or place behind an authenticating TLS reverse proxy |
| Traffic between components is plain HTTP | Readable by anyone who can capture traffic on the Docker or cluster network | Single trusted host; TLS at your gateway in Kubernetes |
| Nothing is deleted automatically | Traces, audits, job rows and artifacts accumulate | Retention policy and scheduled clean-up |
| Most container images use version tags, and models are not pinned to a revision | A changed upstream image or model is picked up on the next install | Internal mirror; review before re-installing |

## 13. Environment assumptions

The stack is secure only while these hold. Each is a control **you** provide; [security.md](security.md) explains
how.

1. **The host is single-tenant**: no untrusted user or process runs on it, and only its administrators are in the
   `docker` group, because loopback is the access boundary for the MCP servers and management UIs (`ADV1`).
2. **A firewall blocks ports 2080-2088, 4000 and 6379** from other machines, or the host is not on a shared network.
3. **Remote access uses SSH tunnels** only, and nothing is published beyond loopback.
4. **MCP clients are trusted** to pass honest tenant and classification values; in Kubernetes, an authenticating
   gateway sits in front of the MCP servers (`ADV2` as a client).
5. **Agents get only the tools they need**, treat search results and captions as untrusted data, and need human
   approval for destructive tools.
6. **Media placed in `inputs/` comes from sources you control**.
7. **Images and models are reviewed** before they are installed or upgraded, and models that need
   `trust-remote-code` are accepted deliberately.
8. **Secret files are protected**: the host disk and backups are encrypted, and the files are never copied into
   version control or shared locations.
9. **Langflow and pgAdmin** are not installed on hosts that anyone other than the administrators can use, or run
   with their login enabled.
10. **A retention policy is defined** for search traces, audit records, job rows and artifacts, and the clean-up is
    scheduled.
11. **Kubernetes clusters are installed and hardened by you**: an authenticating TLS gateway, NetworkPolicies, a
    seccomp profile and encrypted Secrets.
