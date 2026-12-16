# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Run the media MCP server, over the transport the configuration selects.

    MEDIA_MCP_TRANSPORT=stdio python -m media_mcp   # a local interactive client
    MEDIA_MCP_TRANSPORT=http  python -m media_mcp   # a client over Streamable HTTP

This is the composition root and nothing else: it validates configuration, obtains the assembled
server from `media_mcp.composition`, and hands it to a transport. It contains no media logic, no
protocol logic, and no policy — every one of those already has an owner.

Two properties are deliberate:

- **Configuration failures stop the process**, because a server that started without a workspace
  would fail every call in a way that reads like a caller's mistake.
- **The transport is a configuration value rather than a second entry point.** One program serves
  both, so a tool cannot be registered for one transport and missing from the other.

The initialize instructions that tell a client which workspace to address belong to the server
factory, which already holds the execution context they describe. `docs/using/setup.md` carries the
client configuration. Identity comes from here rather than from a tool argument, so a caller cannot
claim to be someone else by passing a different value.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from media_mcp.composition import build_server, provision_context
from media_mcp.configuration import (
    ConfigurationError,
    HttpTransport,
    ServerConfiguration,
)
from media_mcp.execution import LocalExecutionContext
from media_mcp.mcp.http import serve


def report_ready(context: LocalExecutionContext, transport: HttpTransport) -> None:
    """Announce the endpoint and the workspace on stderr, where the JSON-RPC stream is not.

    The address reported is the one bound, not necessarily the one a client dials: a container run
    binds `0.0.0.0` and publishes the port elsewhere. Saying "bound to" keeps that honest instead of
    printing a URL that may not resolve for the reader. The allowed host names are announced beside
    it because a client that dials a name outside that list is answered `421`, and reading the list
    is how an operator diagnoses that in one step.
    """
    print(
        f"media-mcp: bound to http://{transport.host}:{transport.port}{transport.path}",
        file=sys.stderr,
    )
    print(f"media-mcp: allowed hosts {', '.join(transport.allowed_hosts)}", file=sys.stderr)
    print(f"media-mcp: workspace_id={context.workspace_handle.workspace_id}", file=sys.stderr)
    print(
        f"media-mcp: place sources under {Path(context.workspace_root) / 'inputs'}",
        file=sys.stderr,
    )


def main() -> None:
    try:
        configuration = ServerConfiguration.from_environment(os.environ)
    except ConfigurationError as error:
        # stdout carries the JSON-RPC stream, so a startup failure is reported on stderr only.
        print(f"media-mcp: {error}", file=sys.stderr)
        raise SystemExit(2) from error
    context = provision_context(configuration)
    server = build_server(configuration, execution_context=context)
    if configuration.transport == "http":
        report_ready(context, configuration.http)
        serve(server, configuration.http)
        return
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
