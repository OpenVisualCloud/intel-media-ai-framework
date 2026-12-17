# Threat model

This document describes:

- what the stack is built from;
- how it applies core security design principles;
- which assets and security objectives it protects;
- which adversaries and trust domains it spans;
- where it can be attacked, and how;
- which protections the software provides against those attacks.

The model covers the single-host stack that [`installation.sh`](../installation.sh) deploys (see
[installation.md](installation.md)). It describes this release; review it again when you upgrade, add components or
change how the stack is reached.

**Out of scope.** The following are not analysed here. They are controls **your environment** provides;
[security.md](security.md) explains how, and [section 14](#14-environment-assumptions) lists them as assumptions:

- local users and processes on the deployment host calling the unauthenticated loopback services (`ADV1` as a
  caller), and insiders with access to the host (`ADV6` on the host): the host must be single-tenant. A local
  process reading secrets and data or squatting loopback ports stays in scope (`AV8`, `AV9`);
- MCP clients and operators misusing the tools they are given (`ADV2` as a client): the stack has no authorization
  model, so which clients may connect, and with which tools, is decided outside it;
- widening a binding beyond loopback (for example `LITELLM_BIND_ADDR=0.0.0.0`): every port of the stack is
  bound to `127.0.0.1`, and a wider binding is the operator's to firewall;
- retention and deletion schedules for stored data.

## Contents

1. [System overview](#1-system-overview)
2. [Shared responsibility](#2-shared-responsibility)
3. [Security principles](#3-security-principles)
4. [Assets](#4-assets)
5. [Security objectives](#5-security-objectives)
6. [Adversaries](#6-adversaries)
7. [Trust domains](#7-trust-domains)
8. [Architecture diagram: trust domains, attack surfaces and attack vectors](#8-architecture-diagram)
9. [Indirect prompt injection](#9-indirect-prompt-injection)
10. [Attack surfaces](#10-attack-surfaces)
11. [Attack vectors and threats](#11-attack-vectors-and-threats)
12. [Built-in security controls](#12-built-in-security-controls)
13. [Known limitations](#13-known-limitations)
14. [Environment assumptions](#14-environment-assumptions)

## 1. System overview

The Media AI Framework, powered by Intel(R) Agentic Toolkit, exposes media processing, curation and search to AI
agents as [Model Context Protocol](https://modelcontextprotocol.io/) (MCP) tools, backed by models that run on your
host.

| Component | Role | Listens on (single-host install) | Login |
|---|---|---|---|
| media-processing MCP server | 13 tools that probe, sample, clip, chunk, detect, track, OCR, caption and transcribe media with GStreamer / DL Streamer (including native media parsers); sends frames and audio to the model gateway | `127.0.0.1:8765` | None |
| media-curation MCP server | Runs "index this video" as a background job: calls media-processing, then search's `index_chunk` | `127.0.0.1:8766` | None |
| video-curation-search MCP server | Search over indexed video moments; also indexes, deletes, re-indexes and creates text embeddings | `127.0.0.1:8000` | None |
| PostgreSQL + pgvector | Search index (including persisted model output), curation job store, LiteLLM's own database | `127.0.0.1:5432` | Password |
| LiteLLM gateway | OpenAI-compatible gateway in front of every model; admin UI at `/ui` | `127.0.0.1:4000` | Master key |
| vLLM model servers | Reasoning, embedding, rerank, speech recognition and vision models | Not published (internal `model-net`, reached through LiteLLM) | **None** |
| Florence-2 server | Lightweight vision-language model | Not published (internal `model-net`, reached through LiteLLM) | **None** |
| Redis | LiteLLM cache | Not published | Password |
| Control plane | Web dashboard with platform status (served by Vite's dev-grade preview server); reads LiteLLM and MCP health | `127.0.0.1:8080` | Password (`admin`) |
| Langflow | Visual agent-flow builder and runtime calling MCP servers and LiteLLM; stores LiteLLM key in `langflow-data` | `127.0.0.1:7860` | Password (`admin`) |
| Demo UI | Chat front end (served by Vite's dev-grade preview server) that runs the default Langflow flow with a server-side Langflow API key, and shows indexed frames, search hits, execution traces and LiteLLM's model list by reading PostgreSQL (read-only session), LiteLLM and the workspace (read-only mount) directly | `127.0.0.1:5173` | Password (`admin`) |
| Installer | `installation.sh` and `mcp-servers/up.sh`: fetch and patch the Enterprise Agent Toolkit, generate secrets, build and start every container | n/a (runs as you, uses `sudo`) | n/a |

LiteLLM, vLLM, Redis and PostgreSQL come from the
[Enterprise Agent Toolkit](https://github.com/intel/enterprise-agent-toolkit), which the installer fetches at a
fixed revision and patches.

**Main data path.** An agent (an external MCP client, or a Langflow flow that the Demo UI can start) asks
media-curation to index a `workspace://inputs/...` video. media-curation calls media-processing, which reads the
file from the workspace, decodes it with native media parsers and sends frames and audio through LiteLLM to a vision
or speech model. The resulting captions and transcripts go to video-curation-search, which embeds and stores them in
PostgreSQL. Later, an agent calls `search`, and the stored text comes back into the agent's context.

## 2. Shared responsibility

The stack's security comes partly from the software and partly from the environment you run it in. Several
important protections are **not** enforced by the software at all; they hold only if your environment provides
them. The table shows who is responsible for each protection; the last column points to the steps in
[security.md](security.md).

| Protection | Software | Your environment | How |
|---|---|---|---|
| Who can reach LiteLLM (4000) from the network | Loopback binding; Redis and the model servers are not published | **Host or network firewall** if a binding is widened | [§3](security.md#3-network-exposure) |
| Who can call the MCP servers and open the management UIs (Control plane, Langflow, Demo UI) | Loopback binding; Host and Origin checks on MCP servers; Host check on Control plane and Demo UI; a login on each management UI | **Single-tenant host**, OS account control, SSH tunnels, UI passwords kept secret | [§1](security.md#1-choose-and-prepare-the-host), [§3](security.md#3-network-exposure), [§5](security.md#5-langflow) |
| Authentication of MCP clients, tenant and classification enforcement | Not provided | **Authenticating gateway**, trusted clients only | [§6](security.md#6-ai-agents-and-mcp-clients) |
| What an AI agent (or Langflow flow) does with search results, captions and OCR text | Bounds lengths; rejects embedded data URIs in `media-processing` captions and transcripts | **Agent configuration**: tool restrictions, human approval | [§6](security.md#6-ai-agents-and-mcp-clients); [section 9](#9-indirect-prompt-injection) |
| Which media enters the workspace | Confines paths, verifies SHA-256, refuses symlinks and remote URLs | **Media intake process**, workspace permissions | [§7](security.md#7-media-and-data) |
| Confidentiality of secrets on disk | Generates them; stores them with mode `0600` | **Host access control**, encrypted disks and backups | [§4](security.md#4-secrets) |
| Integrity of downloaded images and models | Pinning and hash verification where listed in [section 12](#12-built-in-security-controls) | **Model and image selection**, internal mirrors, upgrade review | [§8](security.md#8-models-and-container-images) |
| Data retention | Provides `delete_content` and a trace purge command | **Retention policy and schedule** | [§7](security.md#retention-and-deletion) |
| Transport encryption | Plain HTTP between components | **Host and network isolation**; TLS at your reverse proxy if exposed | [§3](security.md#3-network-exposure) |

[Section 11](#11-attack-vectors-and-threats) lists, for each attack vector, the mitigations the software provides
and those your environment must provide, and how to validate them.

## 3. Security principles

The table below summarises each security design principle, how it is satisfied by the stack's built-in controls
together with the configuration and environment controls in [security.md](security.md), and any residual gap not
eliminated by configuration or environment alone.

| Principle | Definition | Application in this stack |
|---|---|---|
| Least Privilege | Minimize the access capabilities entities have to the system and to assets (non-root processes, scoped DB accounts, restricted inter-service paths) | Every container, the toolkit's PostgreSQL, Redis, LiteLLM, vLLM and Florence-2 included, runs as a non-root user on the host with a read-only rootfs, all Linux capabilities dropped, `no-new-privileges`, and PID and memory limits ([security.md §8](security.md#container-hardening)); MCP and Demo UI DB access uses `agentuser` (not `postgres` superuser), and the Demo UI opens read-only sessions and mounts the workspace read-only; control plane exposes a GET-only proxy; each component but the control plane holds its own LiteLLM virtual key, limited to its models (Langflow's: every model, model routes only) ([security.md §4](security.md#restricted-keys-one-per-component)), and each MCP container receives only its own settings and secrets; `docker` group, read-only HF token, `0750` workspace permissions, and agent tool sets are restricted per [security.md](security.md) ([§1](security.md#1-choose-and-prepare-the-host), [§2](security.md#2-run-the-installer-safely), [§6](security.md#6-ai-agents-and-mcp-clients), [§7](security.md#7-media-and-data)). **Residual gap:** the MCP containers share `agentic-net`, Langflow runs arbitrary Python flow code, the control plane holds the LiteLLM master key, and the Demo UI holds a writable `agentuser` credential |
| Complete Mediation / Authorization | Authenticate and authorize every call and interface, even inside internal or "secure" networks | LiteLLM enforces API/virtual keys, PostgreSQL and Redis enforce passwords, and MCP servers validate `Host` and `Origin` headers. Access is mediated by a dedicated single-tenant host, loopback bindings (a host firewall for any binding widened beyond loopback), SSH tunnels or an authenticating TLS reverse proxy, enabling login on Langflow, trusted MCP clients with narrow `DEFAULT_ALLOWED_CLASSIFICATIONS` and per-agent tool policies, and separate deployments per security domain ([security.md §1](security.md#1-choose-and-prepare-the-host), [§3](security.md#3-network-exposure), [§5](security.md#5-langflow), [§6](security.md#6-ai-agents-and-mcp-clients)) |
| Fail Safely and Securely | Any failure mode should halt or reject safely rather than leave the system in an open or unknown state | Empty or wildcard (`*`) `Host` allowlists fail startup ([security.md §6](security.md#6-ai-agents-and-mcp-clients)); schema checksum mismatches block startup/init; `media-processing` refuses unverified SHA-256 hashes, symlinks, remote URLs, files over `MEDIA_MCP_MAX_SOURCE_BYTES` ([§7](security.md#7-media-and-data)), and capacity overload (refuse-not-queue); Florence-2 rejects non-`data:` URIs with HTTP 400 and caps payload/pixel sizes; `media-curation` and `video-curation-search` mask unexpected errors. **Residual gap:** `media-curation` has no configurable window-count or queue cap, so degenerate inputs (`interval_ns=1` / `keyframe_window_ns=1` or unknown duration) can exhaust memory and crash-loop (`AV4`) |
| Default Must be Secure | Default configurations, deployments, and examples should ship with security enabled | MCP servers, PostgreSQL, Langflow, the Demo UI, and the control plane bind to `127.0.0.1`, and the model servers publish no port; browser `Origin` allowlists default to empty; generated secrets use mode `0600` (including `postgres/init.sql`); every toolkit port binds to `127.0.0.1` and Redis is not published; Langflow sets `LANGFLOW_SSRF_ALLOWED_HOSTS` to LiteLLM and the MCP servers only. Langflow and pgAdmin logins are on, with generated passwords ([security.md §5](security.md#5-langflow)); every component but the control plane gets a LiteLLM virtual key limited to its models, Langflow's to model routes ([§4](security.md#restricted-keys-one-per-component)); no model runs with `trust-remote-code` ([§8](security.md#8-models-and-container-images)). The Docker daemon's proxy values are in `imf-proxy.env`, mode `0600` ([§4](security.md#4-secrets)) |
| Least Common Mechanism / Do Not Overload Interfaces | Keep interfaces simple and separate distinct authorization flows across different endpoints, processes, or containers | Processing (`media-processing`), orchestration (`media-curation`), search/indexing (`video-curation-search`), monitoring (control plane), agent flow execution (Langflow), and the demo front end (Demo UI) run in separate containers on separate ports; the control plane proxy is read-only. MCP client/gateway tool policies separate read-only tools (`search`, `retrieve_evidence`, `get_index_state`) from mutating tools (`index_chunk`, `delete_content`, `reindex`, `start_curation`, `cancel_curation_job`), and separate deployments isolate distinct security domains ([security.md §6](security.md#6-ai-agents-and-mcp-clients)). **Residual gap:** MCP containers share `agentic-net` |
| Separation of Duty | Separate security-sensitive and administrative functions into distinct modules, services, and flows | Read-only monitoring (control plane) is separated from flow authoring (Langflow) and data-plane MCP tools; schema setup runs in a separate one-shot container; agent configuration separates readers from writers by withholding `index_chunk` from general agents and requiring human approval for `delete_content`, `reindex`, and high-impact tools ([§6](security.md#6-ai-agents-and-mcp-clients)) |
| Simplicity or Economy of Mechanism / Keep it Simple | Minimize complexity and uncommon mechanisms to keep the design understandable, testable, and maintainable | Narrow tool schemas with named prompts (no free-form prompts); Florence-2 accepts `data:` URIs only with no outbound URL fetching; control-plane proxy uses fixed path allowlists; `media-processing` builds offline from one hash-locked wheelhouse. Native decoder (GStreamer/DL Streamer) and dependency complexity is contained through hardened containers, trusted media intake, host/stack patching, and internal mirrors with upgrade review ([security.md §1](security.md#1-choose-and-prepare-the-host), [§7](security.md#7-media-and-data), [§8](security.md#8-models-and-container-images), [§9](security.md#updates)) |
| Defense in Depth | Layer multiple independent controls so that failure of a single control does not compromise the rest of the system | Media handling layers workspace confinement, `O_NOFOLLOW` opens, size caps, read-only snapshots, SHA-256 verification, hardened containers, trusted intake, and encrypted disks ([security.md §1](security.md#1-choose-and-prepare-the-host), [§7](security.md#7-media-and-data)); network access layers loopback binding, `Host`/`Origin` checks, host/network firewalls, outbound/IMDS restrictions, and SSH tunnels or authenticating TLS gateways ([§3](security.md#3-network-exposure)); data and secret handling layers `0600` modes, scoped virtual keys, encrypted backups, parameterised SQL, `make_conninfo`, statement timeouts, audit tables, and log/port monitoring ([§4](security.md#4-secrets), [§9](security.md#monitoring)) |
| Trust No One / Zero Trust | Treat all incoming data and connections as untrusted and validate at every boundary; never assume a network or upstream component is safe | `media-processing` treats workspace files as untrusted (`TD8`), verifies SHA-256 and file types, and sanitizes/bounds outputs (WebVTT escaping, data-URI rejection); `video-curation-search` parameterises all SQL and verifies schema checksums; builds pin and hash-verify dependencies and models, paired with pre-installed Docker/`uv`, internal mirrors, and image/model review ([security.md §2](security.md#2-run-the-installer-safely), [§8](security.md#8-models-and-container-images)); `index_chunk` is withheld from agents and indirect prompt injection (`AV3`) is mitigated via trusted media intake, system-prompt framing, tool restrictions, and human approval ([§6](security.md#6-ai-agents-and-mcp-clients), [§7](security.md#7-media-and-data)); network trust is removed via firewalls and authenticating TLS gateways ([§3](security.md#3-network-exposure)) |
| Psychological Acceptability / Make it Easy for the User | Make security controls easy to deploy and maintain so operators reliably keep them enabled | `installation.sh` and `mcp-servers/up.sh` automate `0600` secret generation, `postgres/init.sql` restriction, loopback binding, UI logins, scoped LiteLLM virtual keys (issued again on every re-run, [§9](security.md#what-a-re-run-of-installationsh-changes)), and health verification; [security.md](security.md) provides copy-paste firewall and trace-purge commands plus an end-to-end checklist ([§10](security.md#10-checklist)). **Residual gap:** a firewall rule for any binding widened beyond loopback, and scheduling trace/artifact retention, remain manual post-install steps |

## 4. Assets

PostgreSQL credentials (`A6`) and PostgreSQL database data (`A7`) are tracked separately because they are stored
and protected differently: credentials live in mode-`0600` plaintext secret files on disk and container
environments, whereas database data resides in the `postgres-data` Docker volume protected by database roles,
parameterised SQL, schema checksums, and encrypted storage/backups.

| ID | Asset | Who should have access: processes, systems, users |
|---|---|---|
| A1 | Source media in the workspace (`inputs/`) | `media-processing` and Demo UI (read); trusted media contributors and operators (write) |
| A2 | Derived data: artifacts, captions, transcripts, detections, embeddings | MCP servers and PostgreSQL (read/write); model services (transient inference); authorized MCP clients/agents, Langflow flows, and Demo UI (read) |
| A3 | Search index integrity | `video-curation-search` and `media-curation` (write); operators (delete/reindex); authorized MCP clients/agents and Langflow flows (read) |
| A4 | Search traces and read audits | `video-curation-search` and PostgreSQL (write/purge); operators and auditors (read) |
| A5 | LiteLLM master key (stored in `.env`, `vault.yml`, `mcp-servers/.env`, `ui/control-plane/.env`, `ui/demo/.env`, and `langflow-data`) | LiteLLM gateway and operators only (services should use scoped virtual keys) |
| A6 | PostgreSQL credentials (`postgres` superuser, `agentuser`, `litellm` passwords in `.env`, `vault.yml`, `postgres/init.sql`, `mcp-servers/.env`, `ui/demo/.env`) | PostgreSQL and operators (`postgres`); `media-curation`, `video-curation-search`, and Demo UI (`agentuser`); LiteLLM (`litellm` role) |
| A7 | PostgreSQL database data (`agentdb`, `curation`, and `litellm` databases in `postgres-data` volume) | PostgreSQL; `video-curation-search` and `media-curation` (`agentdb` via `agentuser`); Demo UI (`agentdb` read-only via `agentuser`); LiteLLM (`litellm` DB); operators |
| A8 | Other secrets: Hugging Face token, Redis password, proxy credentials, Langflow API keys (including `imf-demo-ui` in `ui/demo/.env`) | Installer and model servers (HF token); LiteLLM and Redis (Redis password); Docker/installer (proxy); Langflow and Demo UI (Langflow API key); operators |
| A9 | Model weights and model profiles | Installer and operators (write/verify); `media-processing`, vLLM, and Florence-2 (read) |
| A10 | Host runtime and compute capacity (Docker daemon, operator account, CPU, ~250 GB RAM, disk) | Dedicated host administrators/operators (`docker` group and OS accounts); stack containers and trusted MCP clients (within limits) |

## 5. Security objectives

| ID | Security objective | Description | Protected assets |
|---|---|---|---|
| SO1 | Media and derived-data confidentiality | Unauthorized read access or unintended disclosure of source media and derived artifacts | A1, A2, A4, A7 |
| SO2 | Index, pipeline, and agent integrity | Unauthorized modification or poisoning of indexed media, derived data, and model outputs, and prevent untrusted media content from hijacking AI agent or Langflow tool actions | A1, A2, A3, A7, A9 |
| SO3 | Credential and secret protection | API keys, database credentials, and Redis/proxy/Hugging Face tokens | A5, A6, A8 |
| SO4 | Service access control and isolation | Restrict access to model endpoints, MCP servers, databases, and management UIs (Control plane, Langflow, and Demo UI) | A2, A3, A5, A6, A7, A10 |
| SO5 | Supply-chain and model integrity | Authenticity and integrity of container images, Python/system packages, toolkit revisions, installer scripts, and model weights/profiles before use | A9, A10 |
| SO6 | Host and container containment | Malicious media inputs, compromised containers, or installation workflows from escalating to host OS | A1, A6, A10 |
| SO7 | Service availability and resource bounds | Hardware resources and DOS protection | A7, A10 |
| SO8 | Accountability and data lifecycle control | Logs, traces and controlled retention and deletion of sensitive traces, jobs, and artifacts | A2, A4, A7 |

## 6. Adversaries

The table lists the standard adversary classes evaluated for this stack, whether each class is in scope for this
threat model, and the corresponding system persona in a Media AI Framework deployment.

| ID | Adversary | Is in scope | System persona |
|---|---|---|---|
| ADV1 | Unprivileged Software Adversary - Malware | Yes | A co-located process (malware, a compromised service, or a login session) running on the deployment host under any UID other than the operator's, without `sudo`, `docker`-group membership or added capabilities. **In scope:** reading secrets and data from files and process listings, and binding loopback ports that a stack service has released (`AV8`, `AV9`). **Out of scope:** calling the unauthenticated MCP servers and management UIs on loopback |
| ADV2 | Authorized Software Adversary | Yes | **In scope:** an authorized media contributor whose files reach workspace `inputs/`. **Out of scope:** an MCP client, agent or limited operator misusing the MCP tools or management UIs it is allowed to reach |
| ADV3 | Machine Learning Adversary | Yes | A malicious media content author or adversarial ML client whose media content (visible frame text, spoken audio) or inputs target the stack's VLM, ASR, OCR, detection, embedding, or reranking models |
| ADV4 | System Software Adversary | No | A host root administrator, `docker`-group member, or hypervisor/virtualization administrator with full OS-level control of the host |
| ADV5 | Network Adversary | Yes | A remote host or attacker on a shared LAN, flat lab network, cloud VPC, or external network, including a malicious web page opened in a browser on the host or on a workstation with forwarded ports |
| ADV6 | Malicious Employee | Yes | **In scope:** a malicious or compromised upstream supplier or maintainer with write access to the Enterprise Agent Toolkit, container registries, model repositories, package feeds or installer download scripts, or a malicious contributor to this repository. **Out of scope:** an insider with access to the deployment host |
| ADV7 | Software Side-Channel/Covert-Channel Adversary | No | A co-resident tenant or network observer on shared hardware or infrastructure measuring microarchitectural, power, cache, or timing side channels |
| ADV8 | Malicious Service Provider | No | An untrusted cloud, colocation, or infrastructure hosting provider operating the underlying server or VM |
| ADV9 | Startup Code/SMM Software Adversary | No | An untrusted platform firmware, BIOS/UEFI bootloader, or System Management Mode owner on the host machine |
| ADV10 | Simple Hardware Adversary | No | An unspecialized individual with physical access to the host server, storage media, expansion slots, or debug ports |
| ADV11 | Skilled Hardware Adversary | No | A technically equipped attacker with physical access to the host server and specialized probing, bus-tampering, or fault-injection hardware |
| ADV12 | Hardware Reverse Engineer Adversary | No | A laboratory-equipped specialist with physical access to the host's silicon components and reverse-engineering instrumentation |
| ADV13 | Authorized Adversary | No | A malicious insider at a hardware design, validation, or manufacturing facility with privileged hardware engineering and DFx access |

Why some adversaries are out of scope:

- **`ADV1` as a caller of loopback services.** The MCP servers have no login and trust every
  connection on the host's loopback interface; the UIs have one shared password each. Host and Origin checks stop
  browsers, not local processes, which can send any `Host` header and no `Origin`. Keeping untrusted processes off
  the host is the environment's job ([assumption 1](#14-environment-assumptions)). `ADV1` stays in scope for what the
  software can protect without a login: secret and data files, secrets in process arguments (`AV8`), and the
  loopback ports its own components connect to (`AV9`). The OS does not tell a user from a process: both are a UID,
  so the scope follows from what `ADV1` does, not from how it was started.
- **`ADV2` as an MCP client.** The stack has no authorization model to break: every client that reaches a server
  may call every tool, under one identity, and chooses its own tenant and classification. Deciding which clients may
  connect and which tools each agent gets is the environment's job
  ([assumptions 4 and 5](#14-environment-assumptions)). `ADV2` stays in scope as the source of media files, which
  the software must parse safely (`AV2`).
- **`ADV4`, `ADV7`–`ADV13`** are outside the scope of this software stack and rely on host OS isolation, physical
  security, and infrastructure controls.

## 7. Trust domains

A trust domain is a set of components that share one level of trust and one set of controls. Data or calls that
cross from one domain to another cross a **trust boundary**, and that is where checks must happen. Loopback callers
belong to `TD2 Operator` rather than a separate loopback trust domain, because the host is single-tenant for calls to
loopback services ([assumption 1](#14-environment-assumptions)). Processes under other UIDs (`ADV1`) form `TD9`,
which is untrusted for files, process listings and ports. The last column shows who secures each domain.

| ID | Trust domain | Members | Trust level | Secured by |
|---|---|---|---|---|
| TD0 | Internet and suppliers | Hugging Face, container registries, GitHub, PyPI, npm, astral.sh, get.docker.com, storage.openvinotoolkit.org | Untrusted; content pinned or verified where possible | Software (pinning, hashes) and Environment (mirrors, review) |
| TD1 | Shared network | Other machines on the LAN or VPC, and web pages loaded in browsers | Untrusted | Software (Host and Origin checks) and **Environment** (firewall, segmentation) |
| TD2 | Operator | Whoever runs `installation.sh`, with `sudo` and `docker` group membership, the operator browser, and the processes running under the operator's account | Fully trusted (root-equivalent) | **Environment** (single-tenant host, account control) |
| TD3 | External AI agent / MCP client | Agent runtimes you bring, such as IDE assistants and agent SDK applications, that call the MCP servers directly; `installation.sh` deploys none (the Langflow agent belongs to TD4) | Semi-trusted: may call tools, but its intent can be hijacked | **Environment** (agent configuration) |
| TD4 | Management UIs | Control plane, Langflow, and Demo UI (containers on the stack's network, published on loopback); Langflow also executes agent flows, which the Demo UI starts with a Langflow API key | Privileged; each has one shared login over plain HTTP | Software (read-only proxy, SSRF allowlist, server-side keys, read-only database session) and **Environment** (loopback, SSH tunnels) |
| TD5 | MCP services (`mcp-net` + `agentic-net`) | `media-processing` (including native media parsers), `media-curation`, `video-curation-search` (each receives only its own settings; all three join `agentic-net`) | Trusted code; validates inputs from TD3 and TD4 | Software |
| TD6 | Model serving (internal `model-net`; Redis on internal `db-net`) | LiteLLM, vLLM, Florence-2, Redis | Trusted code running third-party weights; its output is untrusted text | Software and **Environment** (internal networks) |
| TD7 | Data at rest | PostgreSQL (including persisted `AS6` model output), workspace, OpenVINO model cache, model weight volumes, `.env` files (including `ui/demo/.env`), toolkit vault, and `langflow-data` | Most sensitive | Software (file modes, DB roles) and **Environment** (host access, encryption, backups) |
| TD8 | Untrusted media content | The bytes of every input file, including text and speech inside it | **Untrusted** | Software (confinement, verification) and **Environment** (intake) |
| TD9 | Other local UIDs | Processes on the host under any UID other than the operator's, without `sudo` or `docker`-group membership (`ADV1`) | **Untrusted** for files, process arguments and ports; trusted as loopback callers ([assumption 1](#14-environment-assumptions)) | Software (file modes, secrets kept off command lines) and **Environment** (single-tenant host, `hidepid`, checkout mode `0700`) |

## 8. Architecture diagram

<!-- Both diagrams are generated by images/diagrams.py; edit the script, run it, and commit the
     script with the SVG files. -->

![Media AI Framework trust domains, attack surfaces and attack vectors](images/threat_model_architecture.svg)

### Trust boundaries

| Boundary | Crossing | Built-in control | Depends on your environment |
|---|---|---|---|
| TD1 to TD6 | Network to model ports | The model servers and Redis publish no port; LiteLLM (master key) on `127.0.0.1:4000`; Redis password | Host/network firewall only for a binding widened beyond loopback |
| TD1 to TD4, TD5 | Web page in a browser to loopback services (DNS rebinding) | Host and Origin allowlists on all three MCP servers; Vite's Host check on the control plane and Demo UI; Langflow login | Keep allowlists narrow; keep the UI passwords secret ([§5](security.md#5-langflow)); do not expose UIs without authentication |
| TD3, TD4 to TD5 | External agent and Langflow tool calls | Validated arguments, count and time limits (varies by server) | Trusted clients / authenticating gateway: no client authentication; caller chooses tenant and classification |
| TD5, TD7 to TD3, TD4 | Persisted model output (`AS6` in PostgreSQL) and direct OCR/tool output into agent or Langflow context | Length limits, subtitle escaping; data-URI rejection on `media-processing` captions and transcripts | Agent tool policy and human approval: output (including OCR text) is not marked untrusted; the agent must be configured to treat it as data |
| TD4 to TD7 | Demo UI reads indexed frames, input video and frame images directly, bypassing the MCP servers | Read-only PostgreSQL session (`default_transaction_read_only=on`) with a statement timeout; workspace mounted read-only; frame images served only by `<sha256>.jpg` name | Protect `ui/demo/.env`: read-only access is a session setting, and the `agentuser` password in it can also write |
| TD8 to TD5 | Media bytes into the parsers | Path confinement, SHA-256 verification, symlink refusal, size limit, unprivileged read-only container | Trusted media intake: any file in `inputs/` is parsed by complex native code |
| TD9 to TD7, TD2 | Another local UID reading secret and data files, or the operator's process arguments | Secret files written with mode `0600` (`installation.sh`, `up.sh`) | Checkout mode `0700` and `hidepid=2` on `/proc`: the installer passes the LiteLLM master key and database passwords as `curl` and `sed` arguments, the toolkit's `deploy.sh` writes `.env` world-readable before the installer restricts it, and the workspace is created with the default umask |
| TD9 to TD4, TD5, TD6 | Another local UID binding a loopback port that a stack service has released | None: clients connect to fixed `127.0.0.1` ports without verifying the peer | Single-tenant host; monitor for services that are down or crash-looping |
| TD0 to TD2, TD7 | Code, images and weights into the host | Toolkit pinned to a revision; offline hash-locked wheels and digest-pinned base image for `media-processing`; hash-verified PyPI installs for other Python services; SHA-256 checks on `media-processing` models and on `yq` | Image and model review / mirrors: other images (including Langflow) use version tags; three default `media-processing` models download via a container script before SHA-256 checks; installer pipes `uv`/`get.docker.com` scripts; model weights are not pinned to a revision |

## 9. Indirect prompt injection

The risk most specific to this system is that **media content becomes agent instructions**. Text shown in a frame
or spoken in the audio becomes a caption, an OCR result (`run_frame_ocr`) or a transcript. Captions and transcripts
are persisted in PostgreSQL (`AS6` in `agentdb`) and later returned to an agent or Langflow flow, while OCR results
(and untrusted input filenames via `get_curation_job`) return directly to the caller, which cannot tell them apart
from trusted data. The software limits the size and shape of this text but cannot judge its intent, so the decisive
control is how **you** configure the agent.

![Indirect prompt injection: from text in a video to an AI agent](images/threat_model_prompt_injection.svg)

## 10. Attack surfaces

"Tests" summarises what should be tested to verify the controls on each surface.

| ID | Surface | Domain | Exposure | Tests |
|---|---|---|---|---|
| AS1 | media-processing MCP endpoint (`/mcp`, `/health`) | TD5 | `127.0.0.1:8765` | Loopback binding; `Host`/`Origin` rejection on `/mcp` and `/health`; 4 MiB body limit, timeouts, capacity gates, and input validation |
| AS2 | media-curation MCP endpoint (`/mcp`, `/health`) | TD5 | `127.0.0.1:8766` | Loopback binding; `Host`/`Origin` checks on all routes; input/window-bound validation, masked errors, and schema checksum check |
| AS3 | video-curation-search MCP endpoint (`/mcp`, `/health`), including `index_chunk`, `delete_content`, `reindex`, `create_text_embedding` | TD5 | `127.0.0.1:8000` | Loopback binding; `Host`/`Origin` checks on all routes; 4 MiB body limit, SQL injection, DB timeouts, classification filtering, and audit logging |
| AS4 | Control plane, including its read-only proxy to LiteLLM | TD4 | `127.0.0.1:8080` | Loopback binding and `Host` check; GET/HEAD-only and allowlisted proxy paths (no traversal); LiteLLM key absent from browser |
| AS5 | Media parsers: GStreamer demuxers and decoders, MP4 and WAV header parsing | TD5 | Any file in `inputs/` | Malformed/corrupt/oversized MP4, WAV, and video fuzzing; SHA-256 check, size cap, and container hardening (non-root, read-only rootfs, no caps) |
| AS6 | Model and OCR output: captions and transcripts persisted inside PostgreSQL (`agentdb`), plus direct OCR/tool text returned by `media-processing` | TD7 (`PostgreSQL`) | Every indexed caption/transcript, OCR text, and search hit | Length limits, WebVTT escaping, and data-URI rejection; prompt-injection tests verifying adversarial text/speech cannot trigger unintended agent actions |
| AS7 | Workspace (`inputs/`, `artifacts/`) | TD7 | Host directory mounted into media-processing | Path-traversal and symlink refusal (`inputs/` and `artifacts/`), exclusive artifact writes, host directory permissions (`0750`, not readable by other local UIDs), and disk-usage limits |
| AS8 | Installation-time downloads: toolkit, container images (including Langflow), model weights, packages, installer scripts | TD0 | Every install and re-install | Toolkit commit-pin check, hash-locked wheel/package and `yq` SHA-256 verification, model SHA-256 verification (`verify-models`), and Trivy scans |
| AS9 | Secrets on disk and in container environments (`mcp-servers/.env`, each MCP container's own settings, toolkit `.env`/`vault.yml`/`init.sql`, `ui/control-plane/.env`) | TD7 | Configuration files on disk | Mode `0600` on all secret files (including `postgres/init.sql` and `imf-proxy.env`), with no world-readable window during install; no secrets in logs, errors, browser output, or process arguments (`/proc/<pid>/cmdline`); scoped LiteLLM virtual keys |
| AS10 | Langflow web UI and flow runtime (`imf-langflow`) | TD4 | `127.0.0.1:7860` (password login) | Loopback binding; login (`LANGFLOW_AUTO_LOGIN=false`); `LANGFLOW_SSRF_ALLOWED_HOSTS` restriction; LiteLLM key limited to model routes (no admin routes); restricted agent flow tool sets |
| AS11 | Demo UI (`imf-demo-ui`) and its server routes: proxy to the default flow's run, definition and traces in Langflow; frames from PostgreSQL; input video and frame images from the workspace; LiteLLM model list | TD4 | `127.0.0.1:5173` (password login) | Loopback binding and Vite `Host` check; Langflow and LiteLLM keys and the PostgreSQL password kept server-side (absent from browser code); proxy limited to the configured flow; read-only PostgreSQL session; frame-name validation (no traversal) and read-only workspace mount; container hardening (non-root, read-only rootfs, no capabilities) |

## 11. Attack vectors and threats

Each attack vector lists the assets ([section 4](#4-assets)) it threatens. Its attack method opens with its
STRIDE categories: Spoofing, Tampering, Repudiation, Information disclosure, Denial of service or Elevation of
privilege. **Mitigation** combines the built-in controls of [section 12](#12-built-in-security-controls) with the
environment controls of [section 14](#14-environment-assumptions) and [security.md](security.md). **Validation**
states how to check that the mitigation is in place.

| ID | Attack vector | Asset protected | Attack method/type | Mitigations and validation |
|---|---|---|---|---|
| AV1 | DNS rebinding against loopback services | Source media, derived data, search index integrity, search traces and read audits, LiteLLM master key, PostgreSQL database data, other secrets, host runtime and compute capacity | **Spoofing, tampering, information disclosure, denial of service.** A web page opened in a browser on the host, or on a workstation with forwarded ports, rebinds its domain to `127.0.0.1` and calls the unauthenticated MCP servers, the control plane, the Demo UI or Langflow. Through them it reads indexed content and workspace data, invokes indexing and deletion tools, modifies or runs flows, or starts expensive jobs. | **Mitigation:** the three MCP servers enforce a `Host` allowlist with no allowed browser origins and the control plane and Demo UI enforce Vite's `Host` check and Langflow requires a login, while you keep the allowlists narrow and publish no UI without authentication. **Validation:** send requests with a foreign `Host` header, and with an `Origin` header, to every MCP route, the control plane and the Demo UI and confirm each is rejected, and confirm that Langflow asks for a login. |
| AV2 | Malicious media file | Source media, derived data, host runtime and compute capacity | **Elevation of privilege.** An authorized media contributor places a crafted file in `inputs/` that exploits a bug in a GStreamer demuxer or decoder, or in the MP4 or WAV header parsing, to run code inside `media-processing`. The attacker then uses whatever that container can reach, including the shared secrets (`AV6`). | **Mitigation:** `media-processing` confines paths to the workspace, requires a matching SHA-256 and runs non-root with a read-only root file system, all capabilities dropped and no privilege escalation, while you accept media only from trusted sources and keep the host and stack patched. **Validation:** fuzz the parsers with malformed, truncated and oversized MP4, WAV and video files, and confirm with `docker inspect` that the container keeps its non-root user, read-only root file system and dropped capabilities. |
| AV3 | Indirect prompt injection | Derived data, search index integrity, PostgreSQL database data | **Tampering, elevation of privilege.** A media author plants instructions in visible frame text or spoken audio that become captions, OCR results or transcripts, which are stored in PostgreSQL or returned directly to the caller. When an AI agent or Langflow flow reads that text, it can be hijacked into unintended or destructive tool calls ([section 9](#9-indirect-prompt-injection)). | **Mitigation:** callers cannot send free-form prompts, model output is length-limited and `media-processing` captions and transcripts reject data URIs, but the decisive controls are yours: restricted agent tools, human approval for destructive actions and trusted media intake. **Validation:** index test videos that carry adversarial on-screen text and speech, and confirm that agents and Langflow flows reading the resulting captions, transcripts, OCR text and search hits take no unintended action. |
| AV4 | Resource exhaustion through a hijacked agent | Search traces and read audits, PostgreSQL database data, host runtime and compute capacity | **Denial of service.** An agent hijacked through `AV3` floods `media-curation`, which has no queue cap, or `reindex` and `index_chunk`, or abuses the ungated `list_workspace_inputs`, memory-heavy clip rewrites and unchecked `detect_video_events` and `track_objects` envelopes. | **Mitigation:** 4 MiB MCP body limits, per-tool timeouts, refuse-not-queue capacity gates on `media-processing`, count limits, bounded curation plans (at most 30 sampled frames per second, keyframe windows of at least 1 s, a range of at most 15 minutes; a stored plan outside those bounds fails its job once instead of crash-looping) and a database statement timeout bound most requests, while agent tool policy, disk and memory monitoring and artifact clean-up cover what they do not. **Validation:** send oversized bodies, concurrent and long-running requests and degenerate window parameters to each MCP server, and confirm that they are refused or time out. |
| AV5 | Management UI misuse | Source media, derived data, search index integrity, LiteLLM master key, PostgreSQL database data, other secrets, host runtime and compute capacity | **Information disclosure, elevation of privilege.** An attacker who reaches a forwarded port or reverse proxy reads LiteLLM status through the control plane, stored keys and flows through Langflow, or indexed frames, captions, video and traces through the Demo UI. They then run arbitrary Python components in Langflow, or run the default flow and its agent tools through the Demo UI's injected Langflow API key, including `tweaks` that override component settings. | **Mitigation:** the control-plane proxy is GET-only with path allowlists, keys stay server-side, the Demo UI proxy is limited to the configured flow with a read-only database session, and Langflow is loopback-bound with a login, an SSRF host allowlist and a LiteLLM key limited to model routes, while you reach the UIs only through SSH tunnels or an authenticating TLS reverse proxy. **Validation:** confirm that the UIs listen only on loopback, that Langflow requires a login, that the control-plane proxy rejects non-GET methods, traversal and paths outside its allowlist, and that no key appears in browser code. |
| AV6 | Secret theft after a container compromise | Derived data, search index integrity, search traces and read audits, LiteLLM master key, PostgreSQL credentials, PostgreSQL database data, other secrets, host runtime and compute capacity | **Information disclosure, elevation of privilege, tampering.** After compromising an MCP container (`AV2`), the attacker holds only that container's own settings: media-processing's are its LiteLLM key, limited to the vision and speech models, and the proxy settings, but no database password. The model servers (`model-net`) and, from media-processing, the database (`db-net`) are out of direct reach, but every tool of the unauthenticated search and curation MCP servers on `agentic-net` is not, `clear_index`, `delete_content` and `index_chunk` included. From video-curation-search or media-curation they could modify `agentdb` with the `agentuser` credentials. | **Mitigation:** secret files are mode `0600`, the control plane keeps its key server-side and all SQL is parameterised, while scoped LiteLLM virtual keys limit what a stolen key grants and encrypted disks and backups protect the copies at rest. **Validation:** confirm that every secret file is mode `0600`, that each component holds a restricted virtual key rather than the master key (including after every re-run of `installation.sh`), and that such a key is refused on LiteLLM admin endpoints and on models it was not granted. |
| AV7 | Supply-chain compromise | LiteLLM master key, PostgreSQL credentials, other secrets, model weights and profiles, host runtime and compute capacity | **Tampering, elevation of privilege.** A malicious upstream supplier or contributor tampers with toolkit code, version-tagged container images (including Langflow), unpinned model weights, or the piped `uv`, `get.docker.com` and `dlstreamer_samples` scripts. This gives them code execution as the operator or inside the containers, including through a model added with `trust-remote-code`. | **Mitigation:** the toolkit is pinned to a revision, `media-processing` builds offline from hash-locked wheels on a digest-pinned base image, other Python services install hash-verified packages, and `media-processing` models and `yq` are verified by SHA-256, and no model runs code from its repository, while you review and mirror images and models, and pre-install Docker and `uv`. **Validation:** confirm that the installer reports the toolkit at the expected revision, run `make verify-models` (after `make prepare-models MODELS=ultralytics`, since it checks every committed profile) and `make check-python-dependencies` in `mcp-servers/media-processing`, and scan the repository with Trivy (`./check.sh --hook trivy --all`). |
| AV8 | Local secret and data disclosure | Source media, derived data, LiteLLM master key, PostgreSQL credentials, other secrets | **Information disclosure, elevation of privilege.** A process under another local UID reads the LiteLLM master key and the database, LiteLLM and Langflow keys from the `curl` and `sed -i` arguments of `installation.sh` in `/proc/<pid>/cmdline`, or from the toolkit `.env` that `deploy.sh` writes world-readable before the installer restricts it. It also reads source media and `0644` artifacts in a workspace created with the default umask, and reuses the stolen keys against LiteLLM and PostgreSQL. | **Mitigation:** the installer leaves every secret file at mode `0600` and writes the Docker client proxy configuration under `umask 077`, while you keep the checkout at mode `0700`, mount `/proc` with `hidepid=2`, set the workspace to mode `0750` and keep the host single-tenant. **Validation:** as a second, unprivileged user, during and after installation, confirm that the operator's process arguments, the secret files and the workspace contents cannot be read. |
| AV9 | Loopback port squatting | LiteLLM master key, other secrets, host runtime and compute capacity | **Spoofing, denial of service.** A local process binds `127.0.0.1:7860` or `:4000` while Langflow or LiteLLM is restarting, crash-looping or not yet started, and receives the Langflow API key and LiteLLM master key that the Demo UI and Langflow send. It can also bind `:8080`, `:5173` or `:7860` to show the operator a fake control plane, Demo UI or Langflow login page, or hold a port so the service cannot start. | **Mitigation:** the software has no control here because clients connect to fixed loopback ports without verifying the peer, so it relies on a single-tenant host, health and port monitoring ([security.md §9](security.md#monitoring)) and scoped LiteLLM keys that limit what a captured key grants. **Validation:** confirm with `sudo ss -ltnp` that each stack port belongs to the expected container process, and that monitoring alerts when a service is down, crash-looping or its port changes owner. |

### Threat matrix

The matrix maps each asset ([section 4](#4-assets)) against each attack surface ([section 10](#10-attack-surfaces)),
listing the applicable attack vectors (`AV1`–`AV9`) at each intersection (`—` indicates no direct attack vector in
scope).

| Asset | AS1 | AS2 | AS3 | AS4 | AS5 | AS6 | AS7 | AS8 | AS9 | AS10 | AS11 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **A1** Source media (`inputs/`) | AV1 | AV1 | — | — | AV2 | — | AV2, AV8 | — | — | AV1, AV5 | AV1, AV5 |
| **A2** Derived data | AV1 | AV1 | AV1 | — | AV2 | AV3 | AV2, AV3, AV8 | — | AV6 | AV1, AV5 | AV1, AV5 |
| **A3** Search index integrity | — | AV1 | AV1 | — | — | AV3 | AV3 | — | AV6 | AV1, AV5 | AV1, AV5 |
| **A4** Search traces and read audits | — | — | AV1, AV4 | — | — | — | — | — | AV6 | — | — |
| **A5** LiteLLM master key | — | — | — | AV1, AV5 | — | — | — | AV7 | AV6, AV8 | AV1, AV5, AV9 | AV9 |
| **A6** PostgreSQL credentials | — | — | — | — | — | — | — | AV7 | AV6, AV8 | — | — |
| **A7** PostgreSQL database data | — | AV1, AV4 | AV1, AV4 | — | — | AV3 | — | — | AV6 | AV1, AV5 | AV1, AV5 |
| **A8** Other secrets (HF, Redis, proxy, Langflow API keys) | — | — | — | — | — | — | — | AV7 | AV6, AV8 | AV9 | AV1, AV5, AV9 |
| **A9** Model weights and profiles | — | — | — | — | — | — | — | AV7 | — | — | — |
| **A10** Host runtime and compute capacity | AV1, AV4 | AV1, AV4 | AV1, AV4 | AV9 | AV2 | — | — | AV7 | AV6 | AV1, AV5, AV9 | AV1, AV5, AV9 |

## 12. Built-in security controls

The software provides the following controls. Keep them in place: do not edit the compose files in ways that remove
them.

- **Container hardening.** Every container the installer deploys (the toolkit's PostgreSQL, Redis, LiteLLM, vLLM
  engines and Florence-2, the MCP servers, Langflow, pgAdmin, the control plane and the Demo UI) runs as a non-root
  user on the host (under rootless Docker, the containers that use host-owned files run as container uid 0, which
  is that user), drops all Linux capabilities, cannot gain privileges, has a read-only root file system with size-limited
  `nosuid`/`nodev` `tmpfs` mounts, and PID and memory limits; no container uses the host's network. The trivy hook
  checks these rules on every Compose file ([security.md §8](security.md#container-hardening)).
- **Loopback-only binding** of every published port: LiteLLM, PostgreSQL, the MCP servers, the control plane, the
  Demo UI, Langflow and pgAdmin. Redis and the model servers are not published.
- **Network segmentation.** PostgreSQL and Redis are on the internal `docker_db-net`, which media-processing and
  Langflow do not join (they still reach the index through the search server's tools); the vLLM engines and
  Florence-2 are on the internal `docker_model-net` with LiteLLM only, so they have no route to the internet
  ([security.md §3](security.md#network-segmentation)).
- **Workspace confinement in media-processing.**
  - Only `workspace://inputs/...` sources are accepted; remote URLs, symlinks and any path segment that is not a
    plain name (empty, `.`, `..`, or holding a backslash or control character) are refused, in `media-curation`'s
    `start_curation` as well as in `media-processing`.
  - Media tools open files component by component without following links, verify a regular file under the size
    limit (2 GiB by default), copy to a private read-only snapshot, and check the snapshot against the mandatory
    caller-supplied SHA-256. (`list_workspace_inputs` skips `O_NOFOLLOW` and the 2 GiB cap.)
  - Artifacts are written exclusively, without following links, under names derived from hashes (published mode
    `0644` so sibling containers can read them).
- **DNS-rebinding protection** on all three MCP servers: a Host allowlist (loopback and the container's own hostname
  by default) and no allowed browser origins by default. `media-curation` and `video-curation-search` check every
  route, including `/health`, and match allowed names on any port (`CURATION_MCP_HTTP_ALLOWED_*`,
  `SEARCH_MCP_HTTP_ALLOWED_*`); `media-processing` checks `/mcp` and `/health` against exact `host:port` entries
  (`MEDIA_MCP_HTTP_ALLOWED_*`). The control plane and the Demo UI rely on Vite's default Host check.
- **No free-form prompts.** Callers pick a prompt by name; they cannot send their own prompt text to the models.
- **No URL fetching in Florence-2.** The Florence-2 server accepts images only as `data:` URIs, rejects anything else
  with HTTP 400, and caps the payload size and pixel count before decoding.
- **Langflow SSRF restriction.** `LANGFLOW_SSRF_ALLOWED_HOSTS` restricts Langflow's outbound local-network provider
  targets to LiteLLM and the three MCP servers, by container name.
- **No code from model repositories.** No model is started with `trust-remote-code`: vLLM and Florence-2 load every
  model with their own built-in code.
- **No caller-chosen models.** Callers pick a speech or vision model by the name the operator gave it, from the
  models the installer deployed; a name outside that list is refused before any model is called, and no tool accepts
  a model identifier or an address.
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
  Compose's one-shot init container for `video-curation-search`; transactional, audited deletion; every search read
  audited (`read_audit` / `search_trace`).
- **Verified dependencies.** `media-processing` installs Python packages from an offline hash-locked wheelhouse
  with no network access during build on a digest-pinned DL Streamer base image. `media-curation`,
  `video-curation-search` and `florence2` install hash-verified Python packages from PyPI during build.
  `media-processing` models are verified by SHA-256 before publishing and on every load (direct and derived profiles
  also enforce an HTTPS host allowlist; the three `dlstreamer_samples` profiles run an upstream export script in a
  networked container before SHA-256 verification). The installer verifies the `yq` binary it downloads by SHA-256.
- **Secret handling.** Secrets are generated at install time and stored with mode `0600`; the installer also
  restricts the toolkit's `postgres/init.sql` and keeps the Docker daemon's proxy values in `imf-proxy.env`
  ([security.md](security.md#4-secrets)). The control plane adds the LiteLLM key on the server side; it never
  reaches the browser, and the browser configuration is built from an explicit allowlist.
- **Read-only control-plane proxy.** GET and HEAD only, normalised paths, and fixed path allowlists per service.
- **Demo UI server routes.** The Langflow proxy targets only the configured flow's run, definition and trace
  endpoints, adding the Langflow API key on the server side; the Langflow and LiteLLM keys and the PostgreSQL
  password never reach browser code. PostgreSQL sessions are read-only (`default_transaction_read_only=on`) with a
  10 s statement timeout, the workspace is mounted read-only, and frame images are served only by
  `<sha256>.jpg` name.

## 13. Known limitations

These are properties of this release that you cannot change through configuration alone. Each has a compensating
control in [security.md](security.md).

| Limitation | Effect | Compensating control |
|---|---|---|
| The MCP servers have no authentication or authorisation | Anyone who reaches them can use every tool, under one fixed identity (the reason `ADV1` as a loopback caller, and `ADV2` as a client, are out of scope) | Single-tenant host and SSH tunnels |
| The installer passes the LiteLLM master key and database passwords as command arguments, and the toolkit's `deploy.sh` writes its `.env` world-readable until `installation.sh` restricts it | Any local UID can read them from `/proc` while the command runs, or from `.env` during that window (`AV8`) | Checkout mode `0700`; `/proc` mounted with `hidepid=2`; single-tenant host |
| Components connect to fixed loopback ports without verifying the peer | A local process that binds a port while its service is down receives the API keys sent to it (`AV9`) | Single-tenant host; health and port monitoring; scoped LiteLLM keys |
| Tenant and classification are caller-supplied; `get_index_state` skips classification filtering; `media-curation` job read/cancel accept no `tenant` | Isolation between tenants/classifications is not enforced against a dishonest caller, and a gateway cannot scope curation job reads/cancels by `tenant` | Trusted clients only, or one deployment per tenant |
| `index_chunk` accepts bundles with no proof that they came from `media-processing` | Any caller allowed to use it can store arbitrary text under any content identifier | Give `index_chunk` only to the agents and services that need it |
| The control plane holds the LiteLLM master key (it reads LiteLLM's admin routes) | A leaked copy gives full gateway control | Keep the control plane on loopback; protect secret files and backups |
| Model and OCR output is not marked as untrusted | Prompt injection through media content (captions, transcripts, OCR) | Agent tool restrictions and human approval |
| Control plane and Demo UI serve HTTP with `vite preview` (dev-grade server) with one shared login, no roles or rate limit | Not hardened for direct network exposure | Keep on loopback with SSH tunnels, or place behind an authenticating TLS reverse proxy |
| Langflow allows arbitrary Python components | Anyone who signs in on port 7860 can run arbitrary Python in its container, with access to every service on the stack's network and the stored LiteLLM key | Keep on loopback; keep the Langflow password secret ([security.md §5](security.md#5-langflow)) |
| The Demo UI injects a Langflow API key into every flow run it proxies | Anyone who signs in to the Demo UI on port 5173 can run the default flow, and the MCP tools its agent holds, without a Langflow login | Keep on loopback with SSH tunnels; restrict the default flow's tools |
| Traffic between components is plain HTTP | Readable by anyone who can capture traffic on the Docker network | Single trusted host; TLS at your reverse proxy if exposed |
| Nothing is deleted automatically | Traces, audits, job rows and artifacts accumulate | Retention policy and scheduled clean-up |
| Most container images (including Langflow) use version tags, and models are not pinned to a revision | A changed upstream image or model is picked up on the next install | Internal mirror; review before re-installing |

## 14. Environment assumptions

The stack is secure only while these hold. Each is a control **you** provide; [security.md](security.md) explains
how.

1. **The host is single-tenant**: no untrusted user or process runs on it, and only its administrators are in the
   `docker` group, because loopback is the access boundary for the MCP servers and management UIs (`ADV1` as a
   caller). If other local UIDs cannot be avoided, keep the checkout at mode `0700` and mount `/proc` with
   `hidepid=2` to limit `AV8`.
2. **A binding widened beyond loopback is firewalled** (`LITELLM_BIND_ADDR`, the edge profile).
3. **Remote access uses SSH tunnels** only (or an authenticating TLS reverse proxy), and nothing is published beyond
   loopback.
4. **MCP clients are trusted** to pass honest tenant and classification values (`ADV2` as a client).
5. **Agents and Langflow flows get only the tools they need**, treat search results and captions as untrusted data,
   and need human approval for destructive tools.
6. **Media placed in `inputs/` comes from sources you control**.
7. **Images and models are reviewed** before they are installed or upgraded, including the code of any model you
   add with `trust-remote-code`.
8. **Secret files are protected**: the host disk and backups are encrypted, and the files are never copied into
   version control or shared locations.
9. **Langflow** and the **Demo UI** stay bound to loopback, and their passwords
   ([security.md §5](security.md#5-langflow)) are known only to the host administrators.
10. **A retention policy is defined** for search traces, audit records, job rows and artifacts, and the clean-up is
    scheduled.
