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
>
> **Before you start:** read [Demo UI: Usage Boundaries](demo-app-boundaries.md) for the steps to follow and the limits
> to stay within.

## Opening the Application

> **A test video is required:** If you have not uploaded a video to the workspace, refer to
> [Adding Your Own Video](langflow.md#adding-your-own-video).
>
> **One workload at a time:** The default deployment does not support concurrent workload requests. Curation runs one
> job at a time and queues the rest. Media tools refuse a call while they are busy, and the agent stops with the error.
> Every browser session shares one video, one search index and one set of frames.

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
- `frames-full`: Curates video frames and executes object detection. Object detection uses the Ultralytics YOLO
  models (AGPL-3.0), which the installer installs only if you agree to their license (to add them:
  `IMF_YOLO=1 ./installation.sh`). Without them the frames are captioned whole, without object detection, and the job
  says so. See [Object Detection Models (AGPL-3.0)](installation.md#object-detection-models-agpl-30).
- `transcript`: Processes audio and extracts transcripts only.
- `full`: Performs frame curation, object detection, and speech transcription. Without the YOLO models, it runs like
  `frames-full` without them, plus the transcription.

Inspect extracted frames and JSON records under the **Extracted Frames** tab once complete.

## Searching and Summarizing the Video

1. Submit a search prompt (e.g., `Find scenes showing a mango juice box.`).
2. Review the matching frames in **Search Results**.
3. Click **Jump to video** on any result to seek the video player to that timestamp.
4. Request higher-level summaries or queries:
   - `Summarize the curated video.`
   - `What is the transcript of the video?`

## Replacing the Video

Uploading a video while one is loaded asks first, then replaces it and runs **Reset All**: the search index, chat,
results and trace are deleted. The extracted frame images, audit records and the embedding model choice are kept. A
rejected upload deletes nothing, and with no video loaded the upload does not ask. **Reset All** in the header does the
same, with an option to keep the video. Curate the video again afterwards.

## Reviewing Execution Traces and Starting a New Session

Select **Langflow Execution** or view the **Flow Activity** dashboard to inspect latency, token counts, and tool
invocation steps.

![Flow Activity Execution Trace Log](images/demo-execution-traces-new-session-1.png)

Click **New Session** to reset conversation state without affecting the underlying database indexes. Use
**Reset All** to clear them as well.

![New Session Button in Demo UI](images/demo-execution-traces-new-session-2.png)

[← Back to Getting Started](getting-started.md#32-user-guides)
