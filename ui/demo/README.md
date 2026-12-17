# Intel® Media AI Framework Video Intelligence Demo

Demo UI for the Intel® Media AI Framework: chat with the default
Langflow flow to index the workspace video and search it, and watch the
frames, search hits and execution trace as the run progresses.
React + TypeScript + Tailwind CSS + Vite.

The UI does no video processing or inference itself. The flow
(`Default_Media_Curation_Flow`) calls the MCP servers through LiteLLM; the UI
reads what they produce.

## Run

`installation.sh` (step 12, when Langflow is installed) writes `.env` and starts
the container at `http://127.0.0.1:5173`. To do it by hand:

```bash
cp .env.example .env          # then fill in the keys, see below
docker compose up -d --build  # http://127.0.0.1:5173
```

After editing `.env`, apply it with `docker compose up -d`.

The container joins the stack's network (`docker_agentic-net`): it reaches
Langflow, LiteLLM and Postgres by container name, and is published on
`127.0.0.1` only. Sign in as `admin` with `IMF_DEMO_PASSWORD` from `.env`. Reach
it over an SSH tunnel, e.g. `ssh -L 5173:127.0.0.1:5173 <host>`. It mounts the
media-processing workspace read-only at `/workspace`, except `inputs/` (video
uploads), which is writable. The workspace's location and the user the container
runs as come from `.env` (`MEDIA_WORKSPACE_HOST_PATH`, `MEDIA_CONTAINER_UID`,
`MEDIA_CONTAINER_GID`), which `installation.sh` and `mcp-servers/up.sh` keep in
step with the MCP servers. The folders have to exist first: `mcp-servers/up.sh`
creates them as your user, and without them `docker compose up` stops with
"bind source path does not exist" rather than letting Docker create them owned
by root.
Replacing a video asks first, then also runs Reset All (index, chat); with no video yet, it just uploads.

For development (Node 20.19+ or 22.12+):

```bash
npm ci
npm run dev                   # same routes and proxy as the container
```

## Configuration

`.env` is read server-side only (`vite.config.ts`, `vite-demo-server.ts`);
nothing in it reaches browser code. See `.env.example`.

| Key | Used for |
| --- | --- |
| `LANGFLOW_URL`, `LANGFLOW_FLOW_ID`, `LANGFLOW_API_KEY` | the chat: the default flow to run (the header's **Flow** field picks another), and the `x-api-key` the proxy injects |
| `LITELLM_URL`, `LITELLM_API_KEY` | the Models table |
| `PGHOST`, `PGPORT`, `PGDATABASE`, `PGUSER`, `PGPASSWORD` | the Frames and Curation JSON panels (read-only session) |
| `SEARCH_MCP_URL` | **Reset All**: video-curation-search's MCP endpoint (default `http://127.0.0.1:8000/mcp`) |
| `DEMO_TENANT` | the tenant the MCP servers index under (`MEDIA_MCP_TENANT_ID`) |
| `WORKSPACE_DIR` | input video and frame images; set to `/workspace` in the container |

`installation.sh` rewrites the flow ID, both API keys, the Postgres password,
the tenant and `SEARCH_MCP_URL` on every run. It creates a Langflow API key named `imf-demo-ui`
only when the stored one stops working.

## How it works

Server routes (`vite-demo-server.ts`, mounted on both `vite` and
`vite preview`):

| Route | Source |
| --- | --- |
| `/langflow/run`, `/langflow/flow`, `/langflow/traces` | proxied to Langflow with the API key (`vite.config.ts`) |
| `/frames/list?since=<ms>` | `fusion_chunk` rows of type `video_frame`: those indexed since the query was sent, else the latest curation job's |
| `/frames/img/<artifact_id>.jpg` | `<workspace>/artifacts/frames/` |
| `/video/info`, `/video/file` | the newest `.mp4` in `<workspace>/inputs/` (range requests supported) |
| `POST /video/upload?name=<file>.mp4` | raw MP4 body saved to `<workspace>/inputs/` (2 GiB cap, `ftyp` check); every other `.mp4` there is deleted, so it is the only input |
| `POST /reset[?video=1]` | **Reset All**: the search server's `clear_index` for `DEMO_TENANT` (`SEARCH_MCP_URL`), and with `video=1` every `.mp4` in `<workspace>/inputs/`. The frame JPEGs stay: they are media-processing's artifacts (see below) |
| `/models` | LiteLLM `/v1/model/info`: every model and its mode |

Reset All leaves the extracted frames in media-processing's artifact store,
`<workspace>/artifacts/`, which only media-processing writes. To reclaim that
disk space once nothing indexed still needs it, stop the MCP servers
(`cd mcp-servers && docker compose down`), delete `<workspace>/artifacts/`, and
start them again; media-processing recreates the store, and a curation job
samples its frames anew.

Search results come from the `search` tool's output. Langflow has no single
place for a tool's return value: it arrives in the stream's tool log events
and in the execution trace. `src/api/payload.ts` scans every source, unwrapping
JSON-in-a-string and Python `repr` layers, and `src/api/search.ts` recognises
hits by shape (a caption plus a score). A frame hit's `chunk_id`
(`frame:<artifact_id>`) names its thumbnail directly.

```text
src/
├── api/langflow.ts     # runs the flow (streamed) and assembles the result
├── api/payload.ts      # shape-based scanning of Langflow payloads
├── api/search.ts       # search hits from the tool output
├── api/traces.ts       # execution trace -> span tree
├── api/frames.ts, video.ts
├── components/         # one component per panel
├── workspace/          # dockable panel layout
├── types/demo.ts       # UI-owned data types
└── App.tsx             # demo session state
vite-demo-server.ts     # server routes above
vite.config.ts          # env and Langflow proxy
```

## Limitations

- `vite preview` is a development-grade server. Keep it on loopback.
- Frames for the current run are matched by time (`since`), comparing the
  browser's clock with Postgres's. That is exact only while both run on one host.
- The Models table lists every LiteLLM model, not only the ones the flow uses.
- The execution panel needs Langflow tracing. Without it, search hits still
  come from the stream; a search whose output cannot be read is reported in
  the panel rather than shown as empty.
