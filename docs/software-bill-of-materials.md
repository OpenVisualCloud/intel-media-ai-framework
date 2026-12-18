# Intel® Media AI Framework – Software Bill of Materials

[← Back to Getting Started](getting-started.md#24-software-bill-of-materials)

The following bill of materials summarizes the Intel® Media AI Framework’s software components, AI models, and
supporting platform requirements. It lists their versions, purposes, and deployment notes, distinguishing default
components from optional selections. Entries identify pinned versions, minimum requirements, or reference-host values
where applicable; the installed configuration depends on the options selected during setup.

| Component | Version / Value | Used For | Notes |
| :--- | :--- | :--- | :--- |
| **OS** | Ubuntu 24.04 LTS | Host | Verified reference host |
| **CPU** | Intel Xeon with AMX | CPU inference | Required |
| **RAM** | 256 GB recommended | Default model stack | Larger model selections need more |
| **Free disk** | 512 GB recommended | Docker images and models | Allow more for larger models and media |
| **Host commands** | bash; git; curl; make; python3; openssl | Installation and model preparation | Versions not pinned |
| **Intel® Media AI Framework installer** | installation.sh | Install framework stack | Included in this repository |
| **Docker Engine** | 29.1.3 | Container runtime | Verified on reference host |
| **Docker Compose** | >=2.24.4 | Run container stack | Required |
| **uv** | 0.13.13 | Python environment and model preparation | Installer baseline; newer versions accepted |
| **yq** | v4.44.1 | YAML configuration | Installer fallback; existing v4 accepted |
| **Python (host)** | 3.12.3 | Setup and model preparation | Verified on reference host |
| **Intel® Agent Toolkit** | v2.0.1 (10823d3) | Model-serving stack | With `plugins/enterprise-agentic-toolkit.patch` |
| **LiteLLM** | v1.105.7 | Model gateway | Image tag (`litellm-non_root`) |
| **vLLM (CPU)** | v0.35.0 | Local model serving | Image tag |
| **PostgreSQL + pgvector** | pgvector 1.0.0, PostgreSQL 16 | Gateway, search and curation databases | Image tag `pgvector/pgvector:1.0.0-pg16`; PostgreSQL patch version not pinned |
| **Redis Stack** | 7.4.0-v8 | LiteLLM cache | Required by current deployment |
| **Python (Florence-2)** | 3.11 | Florence model service | Image `python:3.11-slim`, pinned by digest |
| **Python (MCP projects)** | >=3.12,<3.13 | MCP service environments | Project compatibility requirement |
| **MCP server: video-curation-search** | 1.0.0 | Video indexing and search | Uses PostgreSQL + pgvector and LiteLLM |
| **MCP server: media-processing** | 0.1.0 | Media processing and analysis | Uses DL Streamer and LiteLLM |
| **MCP server: media-curation** | 0.1.0 | Coordinate processing and indexing | Uses PostgreSQL and both upstream MCP servers |
| **Intel DL Streamer** | 2026.2.0 | Media-processing base | Declared model-profile compatibility |
| **GStreamer** | 1.28.2 | Media pipelines | Declared model-profile compatibility |
| **OpenVINO** | Supplied by DL Streamer | Local model inference | Exact version not verified |
| **yolo26s (FP32)** | Weights release v8.4.0 | Object detection | Optional, AGPL-3.0, downloaded from Ultralytics; the user accepts its license terms (installer question or `IMF_YOLO=1`) |
| **yolo26s-pose (FP32)** | Weights release v8.4.0 | Person tracking | Optional, AGPL-3.0, downloaded from Ultralytics; the user accepts its license terms (installer question or `IMF_YOLO=1`) |
| **Ultralytics** | 8.4.57 | Exports the YOLO26 models to OpenVINO IR | Optional, AGPL-3.0, downloaded from Ultralytics (PyPI) only with the YOLO26 models; the user accepts its license terms |
| **horizontal-text-detection-0001 (FP32)**| Open Model Zoo 2023.0 | Text detection | Default local model bundle |
| **Control plane** | Repository source | Platform management | Included in installer |
| **Demo UI** | Repository source | Interactive media curation | Installed with Langflow |
| **Node.js** | node:22-alpine | Control plane and demo UI | Image tag; patch not pinned |
| **Langflow** | 1.14.1 | Agent workflows | Image tag |

[← Back to Getting Started](getting-started.md#24-software-bill-of-materials)
