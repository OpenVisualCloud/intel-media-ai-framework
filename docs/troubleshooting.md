# Troubleshooting and Known Limitations

[← Back to Getting Started](getting-started.md#40-troubleshooting-and-known-limitations)

## Endpoint Connectivity and Proxy Settings

### Configuring Proxy Bypass

Internal API endpoints behind a corporate proxy require explicit bypass rules. Add internal IP addresses or hostnames to
the `no_proxy` and `NO_PROXY` environment variables before starting applications to avoid `403 Forbidden` errors.

### Example: Connecting a Custom Model Endpoint

For an OpenAI-compatible Qwen3.5-9B service, register these details in LiteLLM:

- **Public model name:** `qwen35-9b-internal`
- **Provider model identifier:** `/llm/models/Qwen3.5-9B`
- **API base:** `http://10.221.xxx.xx/v1` *(internal network IP)*
- **API key:** Endpoint API credential (if required).

Test host-level connectivity first:

```bash
curl --noproxy 10.221.xxx.xx \
  --connect-timeout 5 --max-time 60 \
  http://10.221.xxx.xx/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "/llm/models/Qwen3.5-9B",
    "messages": [{"role": "user", "content": "Hello"}],
    "max_tokens": 10
  }'
```

If host connection succeeds but LiteLLM cannot connect:

1. Append the endpoint IP to `no_proxy` in `enterprise-agent-toolkit/docker/config.cfg`.
2. Append the endpoint IP to `NO_PROXY` in `enterprise-agent-toolkit/docker/.env`.
3. Recreate the LiteLLM container:

   ```bash
   cd enterprise-agent-toolkit/docker
   env -u NO_PROXY -u no_proxy docker compose --env-file .env -f docker-compose.yml up -d --no-deps --force-recreate litellm
   ```

4. Retest connectivity in LiteLLM.

### Connecting Langflow with Custom Model Endpoints

When connecting endpoints directly in Langflow without LiteLLM:

1. Apply `no_proxy` and `NO_PROXY` settings as described above.
2. Add the custom host/IP to `LANGFLOW_SSRF_ALLOWED_HOSTS` in `ui/langflow/compose.yaml`.
3. Recreate the Langflow container to apply the changes.

### Proxy That Inspects TLS

A proxy or firewall that inspects HTTPS traffic re-signs it with its own root CA. The installer checks every download
host first, and stops with `TLS verification to <host> failed (curl exit 60)` when this system does not trust that CA.
Ask your IT team to add your organisation's root CA to the system trust store, then re-run the installer. The
installer points uv and Python at that store, so the CA works for every tool.

Do not disable certificate checks (`curl -k`, `wget --no-check-certificate`, `pip --trusted-host`): they let anyone on
the path read and change the downloads.

## Installer Stops: agentic-postgres Refuses the vault.yml Passwords

Postgres sets its passwords only when it creates its data volume (`docker_postgres-data`). If the host already ran
the stack from another checkout, or `enterprise-agent-toolkit/docker/vault.yml` was deleted after an install, the kept
volume still holds the old passwords. The installer then stops with `agentic-postgres refuses the vault.yml password
of ...` (or, before writing a new vault, `vault.yml is missing, and a new one would not match agentic-postgres's
passwords`). Without this check, LiteLLM and the MCP search schema job would fail with `password authentication
failed`. Choose one:

- **Keep the data:** copy the earlier install's `enterprise-agent-toolkit/docker/vault.yml` into this checkout and run
  `./installation.sh` again.
- **Start afresh:** run `./installation.sh --uninstall` (this deletes the databases), then `./installation.sh`.

## Indexing Fails With ARTIFACT_WRITE_FAILED, or the Installer Stops on the Media Workspace

The MCP containers write the media workspace (`MEDIA_WORKSPACE_HOST_PATH` in `mcp-servers/.env`, default
`mcp-servers/media-processing/.workspace`) as the user who ran the installer, under rootful and rootless Docker alike.
A folder in it that belongs to someone else fails every write there. Installs made with v1.0.0-rc4 or earlier on
rootful Docker can have one: Docker created the demo UI's `artifacts/frames` folder itself, owned by root, so every
curation job failed with `ARTIFACT_WRITE_FAILED` ("The frame artifacts could not be written.").

`mcp-servers/up.sh`, which the installer runs, creates every folder the containers mount and stops when a folder the
containers write into (the workspace itself, `inputs/`, or a folder in `artifacts/` or `.media-mcp/`) belongs to
another user. It names those folders and prints the command for each, for example:

```bash
sudo chown -R 1000:1000 '/home/you/applications.media.ai.framework/mcp-servers/media-processing/.workspace/artifacts'
```

Run them, then run `./installation.sh` again. Files another user owns are fine where they are only read, such as an
input video copied in with `sudo cp`. media-processing also refuses to start on such a folder, naming it in
`docker logs mcp-servers-media-processing-1`.

Under rootless Docker, files that daemon's containers made (owned by a subuid) can also be given back without `sudo`,
through the daemon's own root, which is your user there; for example, with the media-processing image:

```bash
docker run --rm --user 0:0 -v '<the folder>':/w --entrypoint chown media-processing-mcp:compose -R 0:0 /w
```

up.sh checks on every run that the containers' user (`MEDIA_CONTAINER_UID` and `MEDIA_CONTAINER_GID` in
`mcp-servers/.env`) suits the daemon's mode, corrects it after a switch between rootful and rootless Docker, and keeps
the demo UI's `ui/demo/.env` in step. Where the mode cannot be detected, such as Docker-in-Docker, add
`RUN_AS=uid:gid` (for example `RUN_AS=0:0`) to `mcp-servers/.env`; set in the shell instead, it lasts until up.sh
runs without it.

[← Back to Getting Started](getting-started.md#40-troubleshooting-and-known-limitations)
