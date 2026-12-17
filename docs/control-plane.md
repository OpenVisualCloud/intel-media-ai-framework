# Navigating the Control Plane

[← Back to Getting Started](getting-started.md#32-user-guides)

> Default username for the Control Plane app is `admin` at `http://127.0.0.1:8080`, using the `IMF_CP_PASSWORD` value in
> `ui/control-plane/.env`.
>
> Alternatively, you may run the following command to retrieve the value:
>
> ```bash
> grep '^IMF_CP_PASSWORD=' ui/control-plane/.env
> ```

## Built-in Applications and Readiness Check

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

## MCP Tools Catalog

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
configuration and individual tool definitions. See [Model and MCP Server Management with LiteLLM](litellm.md).

[Next: Database Monitoring with pgAdmin →](pgadmin.md)
