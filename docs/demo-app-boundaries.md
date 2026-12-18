# Demo UI: Usage Boundaries

[← Back to Getting Started](getting-started.md#32-user-guides)

The Demo UI is used to test the functionality of the video curation and search pipelines. It works on **one video at a
time**: you upload a video and curate it once. Once the video has been curated, search and summarize can be performed on
the curated video via LLM chat. This page lists what it can do, the one way to use it, and the limits to stay within.
For a guided tour, see the [Demo UI walkthrough video](video-guide.md#7-navigating-the-demo-ui).

## Before You Start

- **Open the UI:** `http://127.0.0.1:5173`. From another computer, first run the SSH tunnel command that
  `installation.sh` prints at the end of its summary.
- **Sign in:** user `admin`, password from `grep '^IMF_DEMO_PASSWORD=' ui/demo/.env`.
- **Sign-in expires 8 hours later, even while you are using it.** After that, or after the Demo UI restarts, chat shows
  `LangFlow request failed (401) ... Sign in first`: log out of the Demo UI and sign in again.
- **Tunnel drops:** if the pages stop loading, the SSH tunnel has timed out. Reconnect it and refresh the page.

## How It Works

Follow these steps in order. Each one depends on the one before.

1. **Upload a video** in the **Video** panel. It is ready when it plays there. After the upload bar reaches 100%, a
   long video can take a minute or more to appear.
2. **Curate it:** send `Start the full video curation process`. The agent replies with a job ID.
3. **Wait for curation to finish:** send `Check the curation job status` until it reports `succeeded` or `partial`.
   A 15-minute video can take a long time to curate.
4. **Ask about it:** for example `Summarize the curated video` or `Find scenes showing a person walking`.
5. **Check the answer:** click **Jump to video** on a search result to see the moment in the video.

- Search and summaries only see what curation has indexed so far. Before step 3 finishes, results are missing or
  incomplete.
- **Extracted Frames** refreshes only when you send a message. During curation it first shows just the frames indexed
  since that message, so the count can drop and then grow. Once the job finishes, it shows the full set.
- **Langflow Execution** shows which tools the agent called and what they returned. Look there when an answer seems
  off.

## Your Video

In the initial preview release the following limitations apply for the video format supported. These limitations are for
initial preview release only.

| Rule | Limit |
| --- | --- |
| Format | `.mp4` only |
| File size | Up to 2 GiB |
| Length | Up to 15 minutes |
| Resolution | Up to 1920×1080 |
| Frame rate | Up to 60 fps |
| File name | Letters, digits, `.`, `_` and `-` only (e.g. `tears_of_steel.mp4`) |

- The UI checks the type, size and name when you upload. Curation checks the length, resolution and frame rate, and
  reports `The selected video stream is not supported.` when a video is outside these limits.
- Need a test video? Use [Tears of Steel](https://studio.blender.org/projects/tears-of-steel/gallery/?asset=42)
  (CC BY 3.0).

## Curation Options

Ask for only what you need. Less work finishes sooner.

| Say | What it indexes |
| --- | --- |
| `Start the full video curation process` | Frames, objects in them, and speech |
| `Curate the video frames only` | Frames with captions |
| `Curate the video frames with object detection` | Frames with captions and objects |
| `Curate the transcript only` | Speech |

- Object detection needs the optional YOLO models, which are not installed by default. Without them, a request with
  object detection, including "Start the full video curation process", still curates the video: the frames are
  captioned whole, without the objects in them, and the agent says that object detection is unavailable. An install
  that already had the Langflow flow keeps its older prompt, which does not pass this on; the job still records it
  in its warnings (`get_curation_job`). To install them, see
  [Object Detection Models (AGPL-3.0)](installation.md#object-detection-models-agpl-30).
- **One curation per video.** If the video already has anything indexed, the agent says so and does not curate again.
  To use another option, click **Reset All**, keep the video, then ask again.

### Object Captions

With object detection, curation also asks for a caption of each frame's most confident objects (up to 8). Whether
you get one depends on the captioning model:

| Captioning model | What each object gets |
| --- | --- |
| `Qwen/Qwen3-VL-30B-A3B-Instruct` | A caption aimed at the object. Best effort: it may also describe the scene around the object. |
| `microsoft/Florence-2-base` | No caption of its own. You get one caption per frame, and the object is still found by its label, e.g. `person`. |

- **Why:** by default, media-curation server uses the `frame-caption-v1` prompt, which sends the whole frame plus
  the object's box, not the object alone. `Qwen/Qwen3-VL-30B-A3B-Instruct` follows the box; Florence-2-base ignores it.
- `frame-caption-v2` cuts the object out first, so both models caption the object itself. It is not supported in
  this demo and is planned for a future release. Details: [media-curation README](../mcp-servers/media-curation/README.md#plans).

## Single Session Support Only

In the initial preview release single session usage is supported only. In future releases multi session support will be
added. For now the following limitations apply

- **One video at a time.** Uploading a new video replaces the current video.
- **One job at a time.** A second curation request waits until the first one finishes.
- **Shared by everyone.** All browsers and sessions see the same video, search index and frames. It is a single-user
  demo.

## Starting new Job or Session

To start a new job or session follow these methods

| Action | Clears | Keeps |
| --- | --- | --- |
| **New Session** | Chat, results and trace | Video, curated index, frames |
| **Reset All** | Chat, results, trace, curated index and frames; the video too, if you choose | The video, if you keep it |
| **Upload a new video** | Same as **Reset All**, and replaces the video | Nothing |

- After **Reset All** or a new video, curate again before you search.
- **Let a running curation job finish before you reset.** A reset does not stop it, the job keeps adding to the
  index, and the Demo UI cannot cancel it. Send `Check the curation job status` until it is done.
- **Stop** in the chat ends the current reply only. It does not cancel a curation job.
- **If anything goes wrong** (the UI hangs, errors repeat, or results look wrong): refresh the page, click
  **Reset All**, then curate again.

## Writing Prompts That Work

> [!CAUTION]
> **The agent can report results it never got.** It is a language model, and it can make up an answer instead of
> calling a tool. This is a known limitation of SLM agents.
>
> - **What it can make up:** job IDs, job status and progress, search results, timestamps, frames, captions, file
>   names and tool errors.
> - **What you can trust:** the tools and the index. Their results are real; only the agent's retelling can be wrong.
> - **How to check:** open **Langflow Execution**. Every real tool call is listed there, highlighted in green, with
>   what it returned.
> - **No tool call listed?** The answer is a guess. Ask again and name the tool, e.g.
>   `Use the search tool to find scenes with a car`.
>
> It is suggested to check every answer you rely on in **Langflow Execution** before you trust it.

The agent answers best when it uses its tools. A vague prompt can make it guess, and a guess may describe things
that are not in the video. Name the action and the subject.

| Instead of | Write |
| --- | --- |
| `start curation` | `Start the full video curation process` |
| `done?` | `Check the curation job status` |
| `red hat` | `Search the curated video for a person wearing a red hat` |
| `what happens?` | `Summarize the curated video` |
| `any cars?` | `Use the search tool to find scenes with a car` |

## Changing the Flow in Langflow

The Demo UI runs the Langflow flow `Default_Media_Curation_Flow`. Changes there change the Demo UI's behavior.

- **Edit a copy:** duplicate the default flow in Langflow and change the copy, so you can always go back. See
  [Langflow Pipeline Designer Walkthrough](langflow.md).
- **Point the Demo UI at it:** in the Demo UI header, click **Edit** next to **Flow**, paste the flow ID (from
  Langflow's **Share** menu), then click **Save**. Clear the field and save to go back to the default flow.
- **Save your edits** (Ctrl+S) in Langflow before you run the flow from the Demo UI.
- **Model choice:** a model picked in the **MAIF Model Selector** is fixed, and prompts cannot change it. Pick
  **Agent decides** to let the prompt choose, e.g. `Curate the video frames using the <model name> captioning model`.
- If the chosen flow is deleted, the next message fails and the **Flow** field resets to the default. Send the
  message again.

[← Back to Getting Started](getting-started.md#32-user-guides)
