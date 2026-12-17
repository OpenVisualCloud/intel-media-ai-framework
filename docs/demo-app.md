# Built-in Video Curation, Search and Summarization Reference Implementation

[← Back to Getting Started](getting-started.md#32-user-guides)

> Default username for the Demo UI app is `admin` at `http://127.0.0.1:5173`, using the `IMF_DEMO_PASSWORD` value in
> `ui/demo/.env`.
>
> Alternatively, you may run the following command to retrieve the value:
>
> ```bash
> grep '^IMF_DEMO_PASSWORD=' ui/demo/.env
> ```

The demo UI provides a reference implementation for video curation, search, and summarization using the Intel® Media AI
Framework.

> **Video Walkthroughs:** We have also provided video walkthroughs to guide you through the demo UI.
> Download the [Demo UI Walkthrough here](video-guide.md#7-navigating-the-demo-ui).

## Opening the Application

> **A test video is required:** If you have not uploaded a video to the workspace, refer to
> [Adding Your Own Video](langflow.md#adding-your-own-video).

Open the demo UI at `http://127.0.0.1:5173` (or forward port 5173). The application loads video assets from the
configured workspace directory.

![Intel Media AI Framework Video Intelligence Demo Application](images/demo-opening-the-application.png)

### Workspace Layout

- **User Chat:** Submit prompts and receive agent responses.
- **Video:** Upload and preview the video with playback controls and metadata.
- **Extracted Frames:** Browse indexed frames, timestamps, and captions.
- **Curation JSON:** View metadata records for selected frames.
- **Langflow Execution:** Review execution traces and tool calls.
- **Intel Media AI Framework Results:** Toggle between text response and structured search results.

## Curating the Video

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

## Searching and Summarizing the Video

1. Submit a search prompt (e.g., `Find scenes showing a mango juice box.`).
2. Review the matching frames in **Search Results**.
3. Click **Jump to video** on any result to seek the video player to that timestamp.
4. Request higher-level summaries or queries:
   - `Summarize the curated video.`
   - `What is the transcript of the video?`

## Reviewing Execution Traces and Starting a New Session

Select **Langflow Execution** or view the **Flow Activity** dashboard to inspect latency, token counts, and tool
invocation steps.

![Flow Activity Execution Trace Log](images/demo-execution-traces-new-session-1.png)

Click **New Session** to reset conversation state without affecting the underlying database indexes.

![New Session Button in Demo UI](images/demo-execution-traces-new-session-2.png)

[← Back to Getting Started](getting-started.md#32-user-guides)
