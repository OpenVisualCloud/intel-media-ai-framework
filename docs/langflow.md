# Langflow Pipeline Designer Walkthrough

[← Back to Getting Started](getting-started.md#32-user-guides)

> Default username for the Langflow app is `admin` at `http://127.0.0.1:7860`, using the `LANGFLOW_SUPERUSER_PASSWORD`
> value in `ui/langflow/.env`.
>
> Alternatively, you may run the following command to retrieve the value:
>
> ```bash
> grep '^LANGFLOW_SUPERUSER_PASSWORD=' ui/langflow/.env
> ```

Langflow provides a visual canvas for building agent workflows. The Intel® Media AI Framework includes a preconfigured
reference graph ready for validation.

> **Video Walkthroughs:** We have also provided video walkthroughs to guide you through Langflow.
> Download the [Langflow Walkthrough here](video-guide.md#6-navigating-langflow).

## Opening the Reference Graph

1. In the Control Plane, select **Pipeline Designer** → **Open Langflow** (or visit `http://127.0.0.1:7860`).

   ![Pipeline Designer Overview Card](images/langflow-opening-reference-graph-1.png)

2. Open the **Intel Media AI Framework** project.
3. Select `Default_Media_Curation_Flow`.

![Langflow Project Workspace](images/langflow-opening-reference-graph-2.png)

## Understanding the Graph

The reference graph connects a chat interface to an agent and three MCP tool components:

- **Chat Input:** Receives the user request.
- **Agent:** Uses the configured language model to interpret requests and call tools.
- **Media Processing tools (`mcp-media`):** Inspects workspace videos and handles video processing operations.
- **Media Curation tools (`media-curation`):** Starts curation jobs and checks progress.
- **Video Curation Search tools (`mcp-search`):** Searches indexed content and retrieves supporting evidence.
- **Chat Output:** Displays agent responses.

![Default Media Curation Flow Graph Composer](images/langflow-understanding-the-graph-1.png)

The graph provides the *MAIF Model Selector* custom component for selecting desired models for each MCP tool.
*Agent decides* option allows the agent to choose models dynamically in prompt or tool execution.

![MAIF Model Selector Component](images/langflow-graph-model-selection.png)

Select any MCP component to review its server selection and tool actions.

![MCP Tools Action Selection Trigger](images/langflow-understanding-the-graph-2.png)

![MCP Available Tools Configuration Dialog](images/langflow-understanding-the-graph-3.png)

## Running the Reference Flow in Playground

### Adding Your Own Video

Before proceeding, ensure you have a video available for processing. There are two approaches to adding your own video
for processing: copying it into the workspace or using the upload interface.

As a starter, you may download the *Tears of Steel* video from the official Blender
website, the video is licensed under CC BY 3.0:

```text
https://studio.blender.org/projects/tears-of-steel/gallery/?asset=42
```

Use the upload interface in the **Demo UI** to add videos to the workspace.
Open the demo UI at `http://127.0.0.1:5173` (or forward port 5173).
Use the default username `admin` and the `IMF_DEMO_PASSWORD` value in `ui/demo/.env`. Navigate to the
**Video** section and click to select or drag-and-drop to upload your file.
Ensure the video shows up in the canvas before proceeding.

![Upload Video Interface](images/demo-ui-upload-video.png)

Alternatively, copy the video into the `inputs/` folder of the media workspace on the host. The workspace is
`MEDIA_WORKSPACE_HOST_PATH` in `mcp-servers/.env` (default `mcp-servers/media-processing/.workspace`):

```bash
cp my-video.mp4 mcp-servers/media-processing/.workspace/inputs/
```

### Running the Playground

Select **Playground** in the upper-right corner to interact with the pipeline.

![Langflow Playground Button](images/langflow-running-playground-1.png)

With a video available in the media workspace:

1. Send: `Index the video in the workspace.` The agent checks for existing indexed content and initiates a curation job.
2. Send: `Check the curation job status.` Repeat until the job finishes.
3. Query content: `Find scenes showing a person walking.`
4. Inspect the agent's thought process, tool execution parameters, and result summary.

![Langflow Playground Interactive Execution](images/langflow-running-playground-2.png)

> **Note:** The reference graph powers the [video demo application](demo-app.md). Duplicate the flow before
modifying it to preserve reference behavior.

[Next: Video Curation, Search and Summarization Demo →](demo-app.md)
