# Media AI Framework: Expected Results and Notes

[← Back to Installation](installation.md#expected-results-and-notes)

## During Installation

- **Progress:** The script runs 13 steps and shows a `✔` for each passed check. If a step fails, the script stops and
  shows the reason.
- **First run:** The first run downloads all images and models. This can take **over an hour**. The script waits up to
  90 minutes for models to start (12 hours if you pick a 30B model). To change the wait time, run
  `WAIT_SECS=<seconds> ./installation.sh`.
- **Crashing engines:** Docker restarts a model engine if it crashes or runs out of memory. The script stops after 3
  restarts, or right away if the engine ran out of memory, and shows which container to check with `docker logs`. To
  change the limit, run `MAX_RESTARTS=<n> ./installation.sh`.
- **Generated files:** The script downloads `enterprise-agent-toolkit/` and saves passwords and keys in `.env` files.
  Git ignores these files. Never commit them.

## After Installation

- **Summary:** The script shows all service addresses, the selected models, memory and disk use, and any warnings.
- **Sign in:** Open the control plane at `http://127.0.0.1:8080`. Sign in as `admin` with the `IMF_CP_PASSWORD` value
  from `ui/control-plane/.env`.
- **Check the containers:** Run `docker ps --format 'table {{.Names}}\t{{.Status}}'`. Every service should show
  `(healthy)`. `mcp-servers-video-curation-search-schema-1` runs once, so `Exited (0)` is normal.
- **Run the smoke tests (optional):** Run `./check.sh --install-only`, then
  `.tools/envs/tests/bin/pytest tests/scenarios/e2e -m smoke`. See [tests/README.md](../tests/README.md) for all tests.

## Services

- **LiteLLM:** LiteLLM connects to the three MCP servers: `video_curation_search`, `media_processing` and
  `media_curation`.
  - Address: `http://127.0.0.1:4000/<name>/mcp`, with the header `x-litellm-api-key: Bearer <master key>`.
  - Tool names start with the server name, for example `media_processing-list_workspace_inputs`.
  - Tool calls time out after 720 seconds (`LITELLM_MCP_CLIENT_TIMEOUT`).
  - MCP servers you add yourself are not changed.
- **Langflow:**
  - Each MCP server is added twice: once directly (`mcp-search`, `mcp-media`, `media-curation`) and once through
    LiteLLM (`mcp-search-litellm`, `mcp-media-litellm`, `media-curation-litellm`). The default flow uses the LiteLLM
    ones.
  - Tool calls time out after 720 seconds (`LANGFLOW_MCP_TOOL_EXECUTION_TIMEOUT` in `ui/langflow/compose.yaml`).
  - Model menus list the models from LiteLLM. The default flow uses the first reasoning model.
  - The `Intel Media AI Framework` project contains `Default_Media_Curation_Flow`. The flow is added only once, so your
    edits are kept. Delete the flow and re-run the script to restore it.
- **Demo UI:** The demo runs at `http://127.0.0.1:5173` (container `imf-demo-ui`). It runs the default flow, shows
  indexed frames and lists the LiteLLM models. Each run updates its settings in `ui/demo/.env`. See
  [ui/demo/README.md](../ui/demo/README.md).
- **Control plane settings:** `ui/control-plane/.env` is created on the first run. Later runs only add missing
  settings. After you edit it, run `docker compose -f compose.yaml -f compose.stack.yaml up -d` in `ui/control-plane/`.

## Re-runs and Ports

- **Re-runs:** Running the script again asks no questions, keeps your settings and takes a few minutes. To change
  models, run `./installation.sh --models`. To remove everything, see [Uninstall](installation.md#uninstall).
- **Ports:**
  - Langflow, the MCP servers, the control plane and the demo UI are only available on `127.0.0.1`. From another
    computer, use an SSH tunnel, for example `ssh -L 8080:127.0.0.1:8080 <host>`.
  - LiteLLM (port 4000) and the model ports are open on all network interfaces. The model ports have no password, so
    block them with a firewall on shared networks.

[← Back to Installation](installation.md#expected-results-and-notes)
