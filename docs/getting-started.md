
# Intel® Media AI Framework – Getting Started Guide

## Revision History

| Date | Revision | Description |
| :--- | :--- | :--- |
| December 2026 | 1.0 | Initial release. |

---

## Contents

- **[1.0 Introduction](#10-introduction)**
  - [1.1 Purpose and Scope](#11-purpose-and-scope)
  - [1.2 Intended Audience](#12-intended-audience)
- **[2.0 Overview of the Product](#20-overview-of-the-product)**
  - [2.1 Key Features and Use Cases](#21-key-features-and-use-cases)
  - [2.2 Supported Hardware and System Requirements](#22-supported-hardware-and-system-requirements)
  - [2.3 Software Architecture](#23-software-architecture)
  - [2.4 Software Bill of Materials](#24-software-bill-of-materials)
  - [2.5 List of Models](#25-list-of-models)
- **[3.0 Getting Started](#30-getting-started)**
  - [3.1 Prerequisite](#31-prerequisite)
  - [3.2 Installation](#32-installation)
  - [3.3 Navigating the Control Plane](#33-navigating-the-control-plane)
    - [3.3.1 Built-in Applications and Readiness Check](#331-built-in-applications-and-readiness-check)
    - [3.3.2 MCP Tools Catalog](#332-mcp-tools-catalog)
  - [3.4 Database Monitoring with pgAdmin](#34-database-monitoring-with-pgadmin)
  - [3.5 Model and MCP Server Management with LiteLLM](#35-model-and-mcp-server-management-with-litellm)
    - [3.5.1 Registering a Custom Model Endpoint](#351-registering-a-custom-model-endpoint)
    - [3.5.2 Registering a Custom MCP Server Endpoint](#352-registering-a-custom-mcp-server-endpoint)
  - [3.6 Langflow Pipeline Designer Walkthrough](#36-langflow-pipeline-designer-walkthrough)
    - [3.6.1 Opening the Reference Graph](#361-opening-the-reference-graph)
    - [3.6.2 Understanding the Graph](#362-understanding-the-graph)
  - [3.7 Built-in Video Curation, Search and Summarization Reference
    Implementation](#37-built-in-video-curation-search-and-summarization-reference-implementation)
    - [3.7.1 Opening the Application](#371-opening-the-application)
    - [3.7.2 Curating the Video](#372-curating-the-video)
    - [3.7.3 Searching and Summarizing the Video](#373-searching-and-summarizing-the-video)
    - [3.7.4 Reviewing Execution Traces and Starting a New
      Session](#374-reviewing-execution-traces-and-starting-a-new-session)
  - [3.8 Uninstalling](#38-uninstalling)
- **[4.0 Troubleshooting and Known Limitations](#40-troubleshooting-and-known-limitations)**
  - [4.1 Endpoint Connectivity and Proxy Settings](#41-endpoint-connectivity-and-proxy-settings)
    - [4.1.1 Configuring Proxy Bypass](#411-configuring-proxy-bypass)
    - [4.1.2 Example: Connecting a Custom Model Endpoint](#412-example-connecting-a-custom-model-endpoint)
    - [4.1.3 Connecting LangFlow with Custom Model Endpoints](#413-connecting-langflow-with-custom-model-endpoints)
  - [4.2 Installer Stops: agentic-postgres Refuses the vault.yml Passwords](#42-installer-stops-agentic-postgres-refuses-the-vaultyml-passwords)

---

## 1.0 Introduction

### 1.1 Purpose and Scope

This document aims to help users get started with the Intel® Media AI Framework. It provides an overview of the
framework's key features, supported hardware, software architecture, and software bill of materials, followed by
step-by-step guidance on prerequisites, installation, and navigation of the control plane, including user and role
management, the model catalog, and the MCP tools registry. It also walks through the pipeline designer and the built-in
reference implementation, and covers upgrading, uninstalling, troubleshooting, and known limitations. Sample
configuration files, environment variables, port lists, and third-party license information are provided in the
appendices.

### 1.2 Intended Audience

This document is intended for solution architects, system integrators, AI and media application developers, and platform
administrators who deploy, configure, and operate the Intel® Media AI Framework. It is also relevant to ecosystem
partners and customers evaluating the framework for media AI and agentic AI workloads on Intel® platforms. Readers
should be familiar with Linux system administration, container technologies such as Docker, and basic AI
inference and media processing concepts.

---

## 2.0 Overview of the Product

### 2.1 Key Features and Use Cases

The Intel® Media AI Framework, powered by the Intel® Agent Toolkit, is a unified framework that bridges media pipelines
and agentic AI. It connects video and audio directly to large language models (LLMs) and vision-language models (VLMs)
and exposes media processing and reasoning capabilities as reusable Model Context Protocol (MCP) tools. This allows
developers to build, optimize, and deploy media reasoning applications on Intel® architecture without manually stitching
together decoders, AI models, and orchestration layers.

Key features in this package include:

- A secured control plane with role-based access control for managing users, models, and tools.
- A model catalog of vision, speech, and language models.
- An MCP tools registry for discovering and registering media, ingestion, and database tools.
- A code-free LangFlow pipeline designer for composing media pipelines into agentic workflows using drag and drop.
- Built-in subgraphs for video curation and semantic search provide ready-to-use starting points that can be customized
  for specific use cases.

The Intel® Media AI Framework is optimized for Intel® Xeon® processors with built-in Intel® Advanced Matrix Extensions
(Intel® AMX), with optional Intel® Arc™ Pro GPUs for more demanding workloads. Models are served through open-source
engines such as vLLM and OpenVINO™. Curated outputs, including frame captions, transcripts, detected objects, and
embeddings, are stored in a vector datastore for retrieval-augmented generation (RAG). Users can then search video
content by meaning and get results as timed moments with supporting evidence.

The current version of the Intel® Media AI Framework supports use cases including video summarization and semantic frame
search. Planned use cases include metadata enhancement, highlight generation, captioning, and translation. The workflows
can be consumed to support applications such as intelligent video editing, dynamic ad insertion, director assistance,
and content creation. These capabilities support media and advertising, content production, broadcast operations, and
enterprise teams, as well as developers, ISVs, and OEM partners building media AI solutions on Intel® platforms.

### 2.2 Supported Hardware and System Requirements

| Component | Minimum Requirements | Recommended Requirements |
| :--- | :--- | :--- |
| **System** | Single-socket server with an Intel® Xeon® processor | Single/Dual-socket server with an Intel® Xeon® processor |
| **Processor** | 4th Gen Intel® Xeon® Scalable processor (formerly code-named Sapphire Rapids) | 6th Gen Intel® Xeon® Scalable processor (formerly code-named Granite Rapids) |
| **CPU Cores** | 32 cores per socket | 48 cores per socket |
| **Processor Features** | Intel® Advanced Matrix Extensions (Intel® AMX); Intel® Advanced Vector Extensions 512 (Intel® AVX-512) | Intel® Advanced Matrix Extensions (Intel® AMX); Intel® Advanced Vector Extensions 512 (Intel® AVX-512) |
| **Memory** | 256 GB | 512 GB |
| **Storage** | 512 GB | 1 TB |
| **GPU (Optional)** | — | Intel® Arc™ Pro GPU B60 or B70 for more demanding workloads |

### 2.3 Software Architecture

The Intel® Media AI Framework provides a layered architecture for building and deploying agentic media AI applications.
It brings together user interfaces, agents, reusable media processing and query subgraphs, orchestration, MCP-based
tools, and AI model services to support workflows such as video, image, and audio processing, media search,
summarization, and content Q&A. The figure below shows the Intel® Media AI Framework architecture.

![Intel® Media AI Framework Architecture](images/software-architecture-1.png)

The Intel® Media AI Framework is built on the Intel® Agent Toolkit, which provides the underlying capabilities for agent
execution, inference, reasoning and planning, memory and state management, deployment, observability, and
infrastructure. Together, these layers form a modular foundation for developing and deploying media AI use cases on
Intel-optimized infrastructure. For detailed information on the Intel® Agent Toolkit, refer to [Intel Agent Toolkit on
GitHub](https://github.com/intel/agent-toolkit/tree/main).

![Intel® Agent Toolkit Architecture](images/software-architecture-2.png)

### 2.4 Software Bill of Materials

For the full list of software components, AI models, and supporting platform requirements, including versions, purposes,
and deployment notes, refer to the [Software Bill of Materials](software-bill-of-materials.md).

### 2.5 List of Models

| Category | Functionality | Throughput Oriented Model | Quality-Oriented Model |
| :--- | :--- | :--- | :--- |
| **Reasoning model** | Reasoning | RedHatAI/Qwen3.5-9B-quantized.w8a8 | Qwen/Qwen3-30B-A3B |
| **Embedding model** | Vector embeddings | BAAI/bge-m3 | BAAI/bge-m3 |
| **Reranker model** | Rank search results | BAAI/bge-reranker-base | BAAI/bge-reranker-v2-m3 |
| **Speech model** | Speech transcription | openai/whisper-small, openai/whisper-large-v3-turbo | openai/whisper-large-v3 |
| **Vision-language model** | Image captions | microsoft/Florence-2-base | Qwen/Qwen3-VL-30B-A3B-Instruct |

---

## 3.0 Getting Started

### 3.1 Prerequisite

The listed Linux utility tools are required:

- `git`
- `curl`
- `make`
- `python3`
- `openssl`
- Docker Engine with Compose v2 2.24.4 or newer.

The installer in Section 3.2 can offer to install these utility tools if they are missing. Alternatively, you can
install them separately as described below:

```bash
sudo apt update
sudo apt install -y git curl make python3 openssl
```

Refer to the official [Docker Engine Installation for Ubuntu](https://docs.docker.com/engine/install/ubuntu/) guide.
Because Docker commands need to be run without `sudo`, refer to [Docker Linux
Post-install](https://docs.docker.com/engine/install/linux-postinstall) to add your user to the `docker` group.

If your organization uses a proxy server to connect to the internet, refer to [Configure Docker daemon
proxy](https://docs.docker.com/engine/daemon/proxy/) to configure Docker daemon proxy support.

### 3.2 Installation

Clone the repository, then start the installer:

```bash
# Request the repository access from your Intel representative
cd applications.media.ai.framework
./installation.sh
```

1. **Proxy Settings Prompt:** Answer the first-run prompts. If your network requires a proxy, enter the proxy details
   when prompted. The installer automatically detects any proxy settings already exported in your environment.

   ![Corporate Proxy Setup Prompt](images/installation-1.png)

2. **Docker Installation Prompt:** If Docker is not installed, the installer offers to install it for you. This requires
   your `sudo` password.

   ![Install Docker Prompt](images/installation-2.png)

3. **Group Membership:** After Docker is installed, restart your terminal session or run `newgrp docker` to activate
   docker group membership. Then rerun `./installation.sh`.

   ![Docker Installed Notification](images/installation-3.png)

4. **Make Dependency:** Follow the on-screen instructions to install `make`. Once installed, rerun the installer.

   ![Install Make Prompt and Log](images/installation-4.png)

5. **Hugging Face Token:** Provide a Hugging Face token when prompted (Optional). Refer to [HuggingFace Security
   Tokens](https://huggingface.co/docs/hub/security-tokens) to retrieve your token.

   ![Hugging Face Token Prompt](images/installation-5.png)

6. **Optional Tools:** Choose whether to install Langflow and pgAdmin (Default – Yes for the Demo to work).

   ![Install Langflow and pgAdmin Prompt](images/installation-6.png)

7. **Model Selection Menu:** Select the models to install. The interactive menu requires at least one selection in each
   category. To skip the interactive menu, export the environment variable `IMF_MODELS=<model>,<model>` prior to running
   the script.

   ![Interactive Model Selection Menu](images/installation-7.png)

8. **Disk Space Verification:** After the selections are confirmed, the installer checks available disk space and
   reports notes or warnings (e.g., download size notice for 30B models).

   ![Model Download Warning and Confirmation](images/installation-8.png)

9. **Execution:** Wait for the installation to complete. The installer runs 12 steps: it fetches and configures the
   toolkit, starts LiteLLM and the model services, prepares and launches the MCP servers, validates the services and
   models, and starts the control plane. The first run downloads container images and models, taking an hour or more
   depending on network connectivity.

   ![Installation Summary and Completed Endpoints](images/installation-9.png)

10. **Verify Services:** Verify the services and confirm running containers:

    ```bash
    docker ps --format 'table {{.Names}}\t{{.Status}}'
    ```

    ![Docker ps Container Verification](images/installation-10.png)

Access to UI services can be done locally on the server (if a display is available) or via SSH port forwarding on a
remote client:

```bash
# Run this on your remote machine:
ssh -L 8080:localhost:8080 -L 5173:localhost:5173 -L 7860:localhost:7860 -L 4000:localhost:4000 -L 5050:localhost:5050 <username>@<remote-ip>
```

Open the services in your browser at the following endpoints:

- **Control Plane:** [http://127.0.0.1:8080](http://127.0.0.1:8080)
- **Demo UI:** [http://127.0.0.1:5173](http://127.0.0.1:5173)
- **Langflow:** [http://127.0.0.1:7860](http://127.0.0.1:7860)
- **LiteLLM:** [http://127.0.0.1:4000](http://127.0.0.1:4000)
- **pgAdmin:** [http://127.0.0.1:5050](http://127.0.0.1:5050)

![Control Plane Dashboard](images/installation-11.png)

![LangFlow UI Main Page](images/installation-12.png)

![LangFlow UI Graph Composer](images/installation-13.png)

![Demo UI](images/installation-14.png)

When the installation is complete, the stack comes with several default components registered and ready:

- **Models:** All models selected during installation are registered in LiteLLM.
- **MCP Servers:** The three supplied MCP servers are registered in both LiteLLM and Langflow.
- **Reference Pipeline:** A reference pipeline is included in Langflow.
- **Demo UI:** The demo UI is brought up automatically, with the default flow pre-registered.

> **Note:** The installer preserves your settings on reruns. To choose and install different models again, run
`./installation.sh --models`. To remove the stack, see [3.8 Uninstalling](#38-uninstalling). For full prerequisites
and notes, see `docs/installation.md`.

### 3.3 Navigating the Control Plane

#### 3.3.1 Built-in Applications and Readiness Check

The Intel® Media AI Framework Control Plane is the central starting point for inspecting the environment and accessing
integrated applications. Use it to review service readiness, view available models and MCP servers, and access pipeline
design and platform administration tools.

Open the Control Plane at `http://127.0.0.1:8080` (or via forwarded SSH port).

![Control Plane Sidebar Navigation](images/control-plane-readiness-check-1.png)

Use the navigation menu on the left to move between pages:

- **Overview:** Review platform information, open integrated applications, and check service readiness.
- **Models & MCP:** View registered models, model health, MCP servers, and tool counts.
- **Pipeline Designer:** Open Langflow to explore and edit pipelines.
- **Data Services:** Review database and storage information, and open pgAdmin.
- **Configuration:** Inspect read-only deployment settings and configured endpoints.
- **Distributed Execution & Observability:** Informational placeholders only.
- **Access Control & Publishing:** Marked as coming later.

![Platform Summary and Core Integrations Cards](images/control-plane-readiness-check-2.png)

The **Open** buttons launch external applications in a new browser tab. These applications may require their own
sign-in.

To check service readiness:

1. Select **Refresh status** in the header.
2. Scroll to **Service readiness**.
3. Review the **Status** and **Summary** for the services and models you plan to use.
4. Check **Current issues and unavailable components** for reported problems.

![Header Controls and Status Indicators](images/control-plane-readiness-check-3.png)

![Service Readiness Status Table](images/control-plane-readiness-check-4.png)

![Current Issues and Unavailable Components](images/control-plane-readiness-check-5.png)

Readiness checks confirm that components are available, not that they work end to end. If a required component remains
unavailable after refreshing, report its name, status, and summary to your administrator.

#### 3.3.2 MCP Tools Catalog

MCP (Model Context Protocol) servers expose tools that pipelines use to process media, curate content, and search
indexed results. Each server provides a set of callable capabilities.

1. Select **Models & MCP** in the navigation menu.
2. Scroll to **MCP availability**.
3. Review each server’s name, tool count, and status.
4. Select **Refresh status** in the header to update information.

![MCP Availability Summary](images/mcp-tools-catalog.png)

The Intel® Media AI Framework includes three default MCP servers:

- **Media Processing:** Inspects videos, extracts frames and audio, and performs analysis such as object detection,
  captioning, and transcription.
- **Media Curation:** Coordinates media processing and indexes the results as a background job.
- **Video Curation Search:** Searches indexed content and retrieves supporting evidence.

The Control Plane provides a server-level summary. Select **Open LiteLLM** at the top of the page to inspect MCP server
configuration and individual tool definitions.

---

### 3.4 Database Monitoring with pgAdmin

The Intel® Media AI Framework stores indexed media information in PostgreSQL with the `pgvector` extension, supporting
vector search. Use pgAdmin to browse databases, inspect tables, and view stored records.

To open pgAdmin, select **Data Services** in the Control Plane, then select **Open pgAdmin**, or navigate directly to
`http://127.0.0.1:5050`.

![Control Plane - Data Services Selected](images/pgadmin-database-monitoring-1.png)

![Data Services Overview and Open pgAdmin Button](images/pgadmin-database-monitoring-2.png)

#### Browsing Database Structure

1. In the left browser panel of pgAdmin, expand the preconfigured `agentic-postgres` server.
2. Expand **Databases** → **agentdb**.
3. Expand **Schemas** to explore stored data:
   - `public`: Media search index tables, including `source_asset`, `fusion_chunk`, and `text_observation`.
   - `curation`: Curation job records, stored in the `job` table.

![pgAdmin Dashboard Overview](images/pgadmin-browsing-database-structure-1.png)

![Expanding agentdb Schemas in pgAdmin](images/pgadmin-browsing-database-structure-2.png)

#### Viewing Table Data

1. Under the required schema, expand **Tables**.
2. Right-click a table, such as `fusion_chunk`.
3. Select **View/Edit Data** → **First 100 Rows**.
4. Review the records in the data grid.

![pgAdmin View Data Menu Navigation](images/pgadmin-viewing-table-data-1.png)

![pgAdmin Table Rows Output Grid](images/pgadmin-viewing-table-data-2.png)

> **Caution:** The default pgAdmin connection has administrative access. Do not edit or delete records while monitoring
the database. Records appear only after media has been curated and indexed.

---

### 3.5 Model and MCP Server Management with LiteLLM

LiteLLM is the model and MCP gateway for the Intel® Media AI Framework. Use its administration interface to review
configuration and register additional custom model or MCP server endpoints.

Open LiteLLM from the Control Plane via **Models & MCP** → **Open LiteLLM**, or navigate to `http://127.0.0.1:4000/ui`.

![Models & MCP Card with Open LiteLLM Link](images/litellm-management-1.png)

Retrieve the generated master key on the deployment host:

```bash
grep '^LITELLM_MASTER_KEY=' enterprise-agent-toolkit/docker/.env
```

Sign in to LiteLLM:

- **Username:** `admin`
- **Password:** *\<Your LiteLLM master key\>*

![LiteLLM Sign-in Window](images/litellm-management-2.png)

After signing in, LiteLLM opens the **Models + Endpoints** page.

![LiteLLM Models + Endpoints Dashboard](images/litellm-management-3.png)

#### 3.5.1 Registering a Custom Model Endpoint

Registering a model connects an existing model service to LiteLLM. It does not download the model or start an inference
server. Before proceeding, obtain the model’s endpoint, model identifier, and any required API credentials.

1. Navigate to **Models + Endpoints** and click **Add Model**.
2. Select the provider matching your service (e.g., `vllm`).
3. Enter connection details:
   - **Model name:** Name used by applications requesting this model via LiteLLM.
   - **Provider model identifier:** Identifier expected by the inference server.
   - **API base:** Model service base URL (e.g., `http://127.0.0.1:8001/v1`).
   - **API key:** Credential required by the model service (if applicable).

![LiteLLM Add Model Form](images/litellm-register-custom-model-1.png)

1. Save the model and confirm it appears in the list.
2. Open its details and select **Test Connection** to verify access.

![LiteLLM Test Connection Button](images/litellm-register-custom-model-2.png)

1. Return to **Models & MCP** in the Control Plane and click **Refresh status** to verify the model appears in the
   catalog.

> **Note:** The endpoint must be reachable from within the LiteLLM container. In container environments, `localhost`
refers to the container itself. Refer to Section 4.1 for corporate proxy environments.

#### 3.5.2 Registering a Custom MCP Server Endpoint

*(Optional: All default framework MCP servers are registered automatically during setup).*

1. In LiteLLM, select **MCP Servers** → **Add New MCP Server**.

![LiteLLM MCP Servers List View](images/litellm-register-custom-mcp-server-1.png)

1. Choose **+ Custom Server**.

![Add MCP Server Selection Modal](images/litellm-register-custom-mcp-server-2.png)

1. Enter server details:
   - **Server name:** Unique name identifying the server.
   - **Server URL:** Complete endpoint path (e.g., `http://media-processing:8765/mcp`).
   - **Transport:** Select transport type (default is `Streamable HTTP`).
   - **Authentication:** Select method and specify credentials if needed.

![Add New MCP Server Configuration Dialog](images/litellm-register-custom-mcp-server-3.png)

1. Save and verify that the server displays as **Connected**. Inspect enabled tools.

![Connection Status and Tool Configuration Checklist](images/litellm-register-custom-mcp-server-4.png)

1. Inspect discovered tools and test them via the tool testing playground.

![LiteLLM MCP Tools Testing Playground](images/litellm-register-custom-mcp-server-5.png)

1. Return to the Control Plane, click **Refresh status**, and verify the server appears under **MCP availability**.

---

### 3.6 Langflow Pipeline Designer Walkthrough

Langflow provides a visual canvas for building agent workflows. The Intel® Media AI Framework includes a preconfigured
reference graph ready for validation.

#### 3.6.1 Opening the Reference Graph

1. In the Control Plane, select **Pipeline Designer** → **Open Langflow** (or visit `http://127.0.0.1:7860`).

![Pipeline Designer Overview Card](images/langflow-opening-reference-graph-1.png)

1. Open the **Intel Media AI Framework** project.
2. Select `Default_Media_Curation_Flow`.

![LangFlow Project Workspace](images/langflow-opening-reference-graph-2.png)

#### 3.6.2 Understanding the Graph

The reference graph connects a chat interface to an agent and three MCP tool components:

- **Chat Input:** Receives the user request.
- **Agent:** Uses the configured language model to interpret requests and call tools.
- **Media Processing tools (`mcp-media`):** Inspects workspace videos and handles video processing operations.
- **Media Curation tools (`media-curation`):** Starts curation jobs and checks progress.
- **Video Curation Search tools (`mcp-search`):** Searches indexed content and retrieves supporting evidence.
- **Chat Output:** Displays agent responses.

![Default Media Curation Flow Graph Composer](images/langflow-understanding-the-graph-1.png)

Select any MCP component to review its server selection and tool actions.

![MCP Tools Action Selection Trigger](images/langflow-understanding-the-graph-2.png)

![MCP Available Tools Configuration Dialog](images/langflow-understanding-the-graph-3.png)

#### Running the Reference Flow in Playground

Select **Playground** in the upper-right corner to interact with the pipeline.

![Langflow Playground Button](images/langflow-running-playground-1.png)

With a video available in the media workspace:

1. Send: `Index the video in the workspace.` The agent checks for existing indexed content and initiates a curation job.
2. Send: `Check the curation job status.` Repeat until the job finishes.
3. Query content: `Find scenes showing a person walking.`
4. Inspect the agent's thought process, tool execution parameters, and result summary.

![Langflow Playground Interactive Execution](images/langflow-running-playground-2.png)

> **Note:** The reference graph powers the video application described in Section 3.7. Duplicate the flow before
modifying it to preserve reference behavior.

---

### 3.7 Built-in Video Curation, Search and Summarization Reference Implementation

#### 3.7.1 Opening the Application

Open the demo UI at `http://127.0.0.1:5173` (or forward port 5173). The application loads video assets from the
configured workspace directory.

![Intel Media AI Framework Video Intelligence Demo Application](images/demo-opening-the-application.png)

##### Workspace Layout

- **User Chat:** Submit prompts and receive agent responses.
- **Video:** Preview the video with playback controls and metadata.
- **Extracted Frames:** Browse indexed frames, timestamps, and captions.
- **Curation JSON:** View metadata records for selected frames.
- **LangFlow Execution:** Review execution traces and tool calls.
- **Intel Media AI Framework Results:** Toggle between text response and structured search results.

#### 3.7.2 Curating the Video

1. Verify the target video is loaded in the **Video** panel.
2. In **User Chat**, enter:

   ```text
   Start the full video curation process
   ```

3. Receive the curation job ID.
4. Periodically submit: `Check the curation job status.`

The `start_curation` tool accepts options based on prompt requests:

- `frames-captioned`: Curates video frames only.
- `frames-full`: Curates video frames and executes object detection.
- `transcript`: Processes audio and extracts transcripts only.
- `full`: Performs frame curation, object detection, and speech transcription.

Inspect extracted frames and JSON records under the **Extracted Frames** tab once complete.

#### 3.7.3 Searching and Summarizing the Video

1. Submit a search prompt (e.g., `Find scenes showing a mango juice box.`).
2. Review the matching frames in **Search Results**.
3. Click **Jump to video** on any result to seek the video player to that timestamp.
4. Request higher-level summaries or queries:
   - `Summarize the curated video.`
   - `What is the transcript of the video?`

#### 3.7.4 Reviewing Execution Traces and Starting a New Session

Select **LangFlow Execution** or view the **Flow Activity** dashboard to inspect latency, token counts, and tool
invocation steps.

![Flow Activity Execution Trace Log](images/demo-execution-traces-new-session-1.png)

Click **New Session** to reset conversation state without affecting the underlying database indexes.

![New Session Button in Demo UI](images/demo-execution-traces-new-session-2.png)

### 3.8 Uninstalling

Run the installer with `--uninstall`. It lists every container, network and volume it is about to remove, then asks
for confirmation:

```bash
./installation.sh --uninstall            # keeps the downloaded models for a later reinstall
./installation.sh --uninstall --purge    # deletes the downloaded models too
```

This deletes the databases, the search index, the Langflow flows and the pgAdmin settings for good. The container
images and the settings and secrets in the checkout stay, so a later `./installation.sh` installs again without
asking anything. Add `--yes` to skip the question (required when no terminal is attached). See the Uninstall section
of `docs/installation.md` for the full list of what is removed and kept.

---

## 4.0 Troubleshooting and Known Limitations

### 4.1 Endpoint Connectivity and Proxy Settings

#### 4.1.1 Configuring Proxy Bypass

Internal API endpoints behind a corporate proxy require explicit bypass rules. Add internal IP addresses or hostnames to
the `no_proxy` and `NO_PROXY` environment variables before starting applications to avoid `403 Forbidden` errors.

#### 4.1.2 Example: Connecting a Custom Model Endpoint

For an OpenAI-compatible Qwen3.5-9B service, register these details in LiteLLM:

- **Public model name:** `qwen35-9b-internal`
- **Provider model identifier:** `/llm/models/Qwen3.5-9B`
- **API base:** `http://10.221.xxx.xx/v1` *(internal network IP)*
- **API key:** Endpoint API credential (if required).

Test host-level connectivity first:

```bash
curl --noproxy 10.221.xxx.xx \
  --connect-timeout 5 --max-time 60 \
  http://10.221.xxx.xx/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "/llm/models/Qwen3.5-9B",
    "messages": [{"role": "user", "content": "Hello"}],
    "max_tokens": 10
  }'
```

If host connection succeeds but LiteLLM cannot connect:

1. Append the endpoint IP to `no_proxy` in `enterprise-agent-toolkit/docker/config.cfg`.
2. Append the endpoint IP to `NO_PROXY` in `enterprise-agent-toolkit/docker/.env`.
3. Recreate the LiteLLM container:

```bash
cd enterprise-agent-toolkit/docker
env -u NO_PROXY -u no_proxy docker compose --env-file .env -f docker-compose.yml up -d --no-deps --force-recreate litellm
```

1. Retest connectivity in LiteLLM.

#### 4.1.3 Connecting LangFlow with Custom Model Endpoints

When connecting endpoints directly in LangFlow without LiteLLM:

1. Apply `no_proxy` and `NO_PROXY` settings as described above.
2. Add the custom host/IP to `LANGFLOW_SSRF_ALLOWED_HOSTS` in `ui/langflow/compose.yaml`.
3. Recreate the LangFlow container to apply the changes.

### 4.2 Installer Stops: agentic-postgres Refuses the vault.yml Passwords

Postgres sets its passwords only when it creates its data volume (`docker_postgres-data`). If the host already ran
the stack from another checkout, or `enterprise-agent-toolkit/docker/vault.yml` was deleted after an install, the kept
volume still holds the old passwords. The installer then stops with `agentic-postgres refuses the vault.yml password
of ...` (or, before writing a new vault, `vault.yml is missing, and a new one would not match agentic-postgres's
passwords`). Without this check, LiteLLM and the MCP search schema job would fail with `password authentication
failed`. Choose one:

- **Keep the data:** copy the earlier install's `enterprise-agent-toolkit/docker/vault.yml` into this checkout and run
  `./installation.sh` again.
- **Start afresh:** run `./installation.sh --uninstall` (this deletes the databases), then `./installation.sh`.
