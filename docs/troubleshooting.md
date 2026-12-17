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

[← Back to Getting Started](getting-started.md#40-troubleshooting-and-known-limitations)
