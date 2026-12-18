
# Intel® Media AI Framework – Getting Started Guide

## Revision History

| Date | Revision | Description |
| :--- | :--- | :--- |
| December 2026 | 26.12-prerelease | Initial pre-production release, for evaluation and testing only. |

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
  - [3.1 Installation](#31-installation)
  - [3.2 User Guides](#32-user-guides)
- **[4.0 Troubleshooting and Known Limitations](troubleshooting.md)**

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

> [!CAUTION]
> **This release is meant for evaluation and functional testing only.** It is a pre-production,
> proof-of-concept release. The `main` branch is under active development
> with additional functionality and performance optimizations to be delivered in future releases.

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

- A control plane for monitoring development tools, models, and MCP servers.
- A model catalog of vision, speech, and language models.
- An MCP tools registry for discovering and registering media, ingestion, and database tools.
- A code-free Langflow pipeline designer for composing media pipelines into agentic workflows using drag and drop.
- Built-in subgraphs for video curation and semantic search provide ready-to-use starting points that can be customized
  for specific use cases.

The Intel® Media AI Framework is optimized for Intel® Xeon® processors with built-in Intel® Advanced Matrix Extensions
(Intel® AMX), with optional Intel® Arc™ Pro GPUs for more demanding workloads. Models are served through open-source
engines such as vLLM and OpenVINO™. Curated outputs, including frame captions, transcripts, detected objects, and
embeddings, are stored in a vector datastore for retrieval-augmented generation (RAG). Users can then search video
content by meaning and get results as timed moments with supporting evidence.

The current version of the Intel® Media AI Framework supports use cases including video summarization and semantic frame
search. Future versions planned to expand into video content creation, translation, and video editing capabilities.
The workflows can be consumed to support applications such as intelligent video editing, dynamic ad insertion,
director assistance,
and content creation. These capabilities support media and advertising, content production, broadcast operations, and
enterprise teams, as well as developers, ISVs, and OEM partners building media AI solutions on Intel® platforms.

### 2.2 Supported Hardware and System Requirements

The system should be installed with **Ubuntu 24.04 Desktop LTS**, and meet the hardware and system requirements listed below.

| Component | Minimum Requirements | Recommended Requirements |
| :--- | :--- | :--- |
| **System** | Single-socket server with an Intel® Xeon® processor | Single/Dual-socket server with an Intel® Xeon® processor |
| **Processor** | 4th Gen Intel® Xeon® Scalable processor (formerly code-named Sapphire Rapids) | 6th Gen Intel® Xeon® Scalable processor (formerly code-named Granite Rapids) |
| **CPU Cores** | 32 cores per socket | 48 cores per socket |
| **Processor Features** | Intel® Advanced Matrix Extensions (Intel® AMX); Intel® Advanced Vector Extensions 512 (Intel® AVX-512) | Intel® Advanced Matrix Extensions (Intel® AMX); Intel® Advanced Vector Extensions 512 (Intel® AVX-512) |
| **Memory** | 256 GB | 512 GB |
| **Storage** | 512 GB | 1 TB |
| **GPU (Optional)** | — | Intel® Arc™ Pro B60 or B70 GPU for more demanding workloads |
| **Supported List of Models** (see [supported models](#25-list-of-models)) | Throughput-oriented models | Throughput and Quality-oriented models |

### 2.3 Software Architecture

The Intel® Media AI Framework provides a layered architecture for building and deploying agentic media AI applications.
It brings together user interfaces, agents, reusable media processing and query subgraphs, orchestration, MCP-based
tools, and AI model services to support workflows such as video, image, and audio processing, media search,
summarization, and content Q&A. The figure below shows the Intel® Media AI Framework architecture.

![Intel® Media AI Framework Architecture](images/architecture_overview.svg)

The Intel® Media AI Framework is built on the Intel® Agent Toolkit, which provides the underlying capabilities for agent
execution, inference, reasoning and planning, memory and state management, deployment, observability, and
infrastructure. Together, these layers form a modular foundation for developing and deploying media AI use cases on
Intel-optimized infrastructure. For detailed information on the Intel® Agent Toolkit, refer to [Intel Agent Toolkit on
GitHub](https://github.com/intel/agent-toolkit/tree/main).

![Intel® Agent Toolkit Architecture](images/agent-toolkit.png)

### 2.4 Software Bill of Materials

For the full list of software components, and supporting platform requirements, including versions, purposes,
and deployment notes, refer to the [Software Bill of Materials](software-bill-of-materials.md).

### 2.5 List of Models

| Category | Functionality | Throughput-Oriented Models | Quality-Oriented Models |
| :--- | :--- | :--- | :--- |
| **Reasoning model** | Reasoning | RedHatAI/Qwen3.5-9B-quantized.w8a8 | Qwen/Qwen3-30B-A3B |
| **Embedding model** | Vector embeddings | BAAI/bge-m3 | BAAI/bge-m3 |
| **Reranker model** | Rank search results | BAAI/bge-reranker-base | BAAI/bge-reranker-v2-m3 |
| **Speech model** | Speech transcription | openai/whisper-small,openai/whisper-large-v3-turbo | openai/whisper-large-v3 |
| **Vision-language model** | Image captions | microsoft/Florence-2-base | Qwen/Qwen3-VL-30B-A3B-Instruct |

## 3.0 Getting Started

### 3.1 Installation

For the step-by-step installer walkthrough, UI endpoints, post-install verification, and uninstalling,
refer to the [Installation Guide](installation.md).

You may skip this section if you have already installed the Media AI Framework and completed the initial setup.

After installing the Media AI Framework, review the
[post installation security guide](security.md#3-network-exposure) for detailed guidance on securing your deployment.

### 3.2 User Guides

- [Navigating the Control Plane](control-plane.md): built-in applications, readiness checks and the MCP tools catalog
- [Video Curation, Search and Summarization Demo](demo-app.md): curate, search and summarize a video in the demo UI
- [Demo UI: Usage Boundaries](demo-app-boundaries.md): how to use the demo UI and the limits to stay within
- [Database Monitoring with pgAdmin](pgadmin.md): browse the indexed media tables
- [Model and MCP Server Management with LiteLLM](litellm.md): manage registered model and MCP server endpoints,
  optionally adding a custom model or MCP server
- [Langflow Pipeline Designer Walkthrough](langflow.md): add a test video, open and run the reference graph
- [Video Walkthroughs](video-guide.md) (additional guide): a collection of short demo videos for installing, using and
  uninstalling the framework

## 4.0 Troubleshooting and Known Limitations

See [Troubleshooting and Known Limitations](troubleshooting.md) for proxy, endpoint connectivity and installer issues.
