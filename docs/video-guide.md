# Video Walkthroughs

[← Back to Getting Started](getting-started.md#32-user-guides)

Short demo videos of the Media AI Framework, from installation through the UIs to uninstall. Each section lists the key
moments and links to the full guide.

## Contents

- [1. Fresh Install](#1-fresh-install)
- [2. Choosing Models](#2-choosing-models)
- [3. Automatic CPU Placement](#3-automatic-cpu-placement)
- [4. Opening the UIs](#4-opening-the-uis)
- [5. Navigating LiteLLM](#5-navigating-litellm)
- [6. Navigating Langflow](#6-navigating-langflow)
- [7. Navigating the Demo UI](#7-navigating-the-demo-ui)
- [8. Navigating pgAdmin and Langflow Traces](#8-navigating-pgadmin-and-langflow-traces)
- [9. Uninstall and Purge](#9-uninstall-and-purge)

## 1. Fresh Install

A full first-time install with `./installation.sh`, which deploys the stack with model engines bound to CPU cores.

[⬇ Download: Fresh install (0:45, 10 MB)](videos/installation-full.mp4)

- 0:01 `./installation.sh --help`
- 0:05 Proxy and Hugging Face token prompts
- 0:12 Yes/no options and model selection
- 0:21 Wait for the model download and the remaining install steps
- 0:40 Final summary with the SSH tunnel commands

Details: [Installation](installation.md)

## 2. Choosing Models

A re-run with `--models` to change the selected models. Choose based on your use case (throughput or quality), and
check that you have enough storage and memory for them.

[⬇ Download: Choosing models (0:17, 1.8 MB)](videos/installation-models.mp4)

- 0:05 `./installation.sh --models`
- 0:07 Tick or untick models in the checkbox list

Details: [Installation](installation.md), [Hardware optimization](hardware_optimization.md)

## 3. Automatic CPU Placement

Install with `IMF_CPUS=auto` to turn off core binding and let vLLM place the engines.

[⬇ Download: Automatic CPU placement (0:18, 1 MB)](videos/installation-auto.mp4)

- 0:03 `IMF_CPUS=auto ./installation.sh`
- 0:14 The installer's `IMF_CPUS=auto` message

Details: [Installation](installation.md), [Hardware optimization](hardware_optimization.md)

## 4. Opening the UIs

Open each UI from the Control Plane, then the Demo UI by its URL.

Logins: [Control Plane](expected-results-and-notes.md#after-installation), [LiteLLM](litellm.md). Langflow, pgAdmin
and Demo UI logins are in the install summary ([section 1](#1-fresh-install)).

[⬇ Download: Opening the UIs (1:32, 3.2 MB)](videos/opening-uis.mp4)

- 0:00 Control Plane: open `localhost:8080` and log in
- 0:09 Overview tab
- 0:12 Models & MCP tab
- 0:15 Pipeline Designer tab
- 0:17 Data Services tab
- 0:22 LiteLLM: log in, model endpoints
- 0:35 Langflow: log in
- 0:50 Langflow default graph
- 0:52 pgAdmin: log in, dashboard
- 1:14 Demo UI: open `localhost:5173` and log in

Details: [Open the UIs](installation.md#open-the-uis), [Navigating the Control Plane](control-plane.md)

## 5. Navigating LiteLLM

Browse the MCP servers and their tools, then register a custom model. If the endpoint needs extra proxy settings, see
[Endpoint Connectivity and Proxy Settings](troubleshooting.md#endpoint-connectivity-and-proxy-settings).

[⬇ Download: LiteLLM (0:58, 4.1 MB)](videos/litellm.mp4)

- 0:01 MCP server registry
- 0:05 Tools of an MCP server
- 0:24 Models + Endpoints tab: Add Model (`custom_model_name`, `http://custom_endpoint/v1`)
- 0:45 Test Connect, then Add Model
- 0:50 Model details JSON

Details: [Model and MCP Server Management with LiteLLM](litellm.md)

## 6. Navigating Langflow

Tour the default graph, add a model selector and an MCP server, then run the flow in the Playground.

[⬇ Download: Langflow (1:38, 9.1 MB)](videos/langflow.mp4)

- 0:03 Default graph: MCP server component, its tools and descriptions
- 0:23 MAIF Model Selector dropdown
- 0:28 Agent: Language Model dropdown, Manage model providers, endpoint on/off
- 0:43 Agent Instructions
- 0:50 Add a MAIF Model Selector from the left panel; remove unused fields (ASR, VLM, Reranker) to keep it clean
- 1:03 MCP Servers tab: add `mcp-search`, view its details, add a new server
- 1:28 Playground: prompt `hello!`, agent reply (an alternative to the Demo UI)

Details: [Langflow Pipeline Designer Walkthrough](langflow.md)

## 7. Navigating the Demo UI

The Demo UI is the recommended way to run the pipeline end to end and see what it can do.

[⬇ Download: Demo UI (2:13, 11.6 MB)](videos/demo-ui.mp4)

- 0:01 Customize the layout by dragging the panel tabs
- 0:10 Upload a video to the workspace
- 0:22 Set the Langflow flow ID (copied from Langflow's Share menu)
- 0:33 Prompt `Start the full video curation process`: the agent starts the curation job; show the curation JSON tab
- 0:57 Prompt `check job status`: the job succeeds; show the Langflow execution trace and the extracted frames
- 1:20 Prompt `summarize the video`: the agent calls the search tool and returns a summary
- 1:37 Prompt `search for frames with mango juice box`: matching frames in the search results; Jump to video shows
  the box in the original video
- 2:05 New session, Reset all (removes the video), log out

Details: [Video Curation, Search and Summarization Demo](demo-app.md)

## 8. Navigating pgAdmin and Langflow Traces

Inspect stored data in pgAdmin, then the agent run history in Langflow's Traces.

[⬇ Download: pgAdmin and Langflow traces (0:48, 3.9 MB)](videos/pgadmin-traces.mp4)

- 0:05 agentdb: `job` table, View All Data, showing all previous curation jobs
- 0:17 public: `artifact` table, View All Data
- 0:26 public: `indexing_record` table, first 10 rows
- 0:33 Switch to Langflow
- 0:35 Traces in the left panel: the last 2 runs, with agent inputs, outputs, tool calls and JSON

Details: [Database Monitoring with pgAdmin](pgadmin.md), [Expected results and notes](expected-results-and-notes.md)

## 9. Uninstall and Purge

Remove the stack, then remove it again with `--purge` to also delete downloaded models and caches.

[⬇ Download: Uninstall and purge (0:21, 1.7 MB)](videos/uninstall-purge.mp4)

- 0:01 `./installation.sh --uninstall`
- 0:11 `./installation.sh --uninstall --purge`
- 0:16 Purge asks whether to also delete the saved settings and secrets (`.env` files, `vault.yml`)

Details: [Uninstall](installation.md#uninstall)
