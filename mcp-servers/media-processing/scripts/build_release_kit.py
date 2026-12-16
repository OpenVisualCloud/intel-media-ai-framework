# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Assemble everything another team needs to call these tools, and nothing else.

    python scripts/build_release_kit.py --image ghcr.io/<org>/media-processing-mcp-server:0.1.0
    python scripts/build_release_kit.py --image <ref> --save-image

**The image is the deliverable; this is what travels beside it.** The tools need GStreamer 1.28.2 and
DL Streamer 2026.2.0 from the pinned base, so source alone does not run them — a consumer who has the
wheel and not the image has a package that imports and cannot decode a frame. What a consumer cannot
read off the image is the endpoint to dial, the arguments each tool takes, the failure codes to branch
on, and the three limits that are properties of one process rather than of the API. Those are here.

Two things are deliberately absent. **No `docs/` tree**: the two reference documents a caller actually
needs are copied and their outbound links flattened, so nothing in the kit dangles. **No model cache**:
the seven tools a consumer starts with need none, the two that do are experimental, and model bytes stay
out of anything that ships.

`--save-image` adds a gzipped `docker save` tarball for a consumer with no registry access. It is
around a gigabyte, so the default is to name the image and let them pull it.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess  # nosec B404 - runs docker save and gzip with fixed argv lists, no shell
import sys
from dataclasses import asdict
from pathlib import Path
from typing import cast

from media_mcp.configuration import DEFAULT_HTTP_PORT, HTTP_PATH

# The repository root is on the path when this runs from `make release-kit`; `publication/` is
# build-time tooling and never ships inside the image or the wheel.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from publication.tool_surface import advertised_tools  # noqa: E402  (path bootstrap above)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
VERSION = "0.1.0"
# Copied whole, because a caller reads them end to end. Every other document stays here.
COPIED_DOCUMENTS = {
    Path("docs/using/tool-api.md"): Path("tool-api.md"),
    Path("docs/using/error-codes.md"): Path("error-codes.md"),
}
COPIED_FILES = {
    Path("LICENSE"): Path("LICENSE"),
    Path("THIRD-PARTY-PROGRAMS"): Path("THIRD-PARTY-PROGRAMS"),
}
COPIED_TREES = {
    # The published contracts live above this server, in the repository's `contracts/`. The kit still
    # carries them under `schemas/media-mcp`, because that is the path its own README names and a
    # consumer never sees this repository's layout.
    Path("../../contracts/media-mcp"): Path("schemas/media-mcp"),
}
MARKDOWN_LINK = re.compile(r"\[([^\]]+)\]\((?!https?://)([^)]+)\)")


def _flattened(markdown: str, kept: set[str]) -> str:
    """Turn every link whose target is not in the kit into the plain text it carried.

    A copied document keeps its prose and loses its dangling links. The alternative is copying the
    whole documentation set to satisfy a link checker nobody runs on the consumer's side.
    """

    def replace(match: re.Match[str]) -> str:
        text, target = match.group(1), match.group(2)
        return match.group(0) if target.split("#")[0] in kept else text

    return MARKDOWN_LINK.sub(replace, markdown)


def _copy_documents(destination: Path) -> None:
    kept = {path.name for path in COPIED_DOCUMENTS.values()} | {""}
    for source, relative in COPIED_DOCUMENTS.items():
        text = (REPOSITORY_ROOT / source).read_text(encoding="utf-8")
        (destination / relative).write_text(_flattened(text, kept), encoding="utf-8")


def _copy_trees(destination: Path) -> None:
    for source, relative in COPIED_TREES.items():
        shutil.copytree(
            REPOSITORY_ROOT / source,
            destination / relative,
            # `published-shape-seals.json` and the contracts README moved *into* the copied family
            # directory when the contracts moved to the repository root. Neither belongs in a kit:
            # the ledger is our version gate, and the README's links point into this server's tree.
            # Named here so the kit ships exactly what it shipped before that move.
            ignore=shutil.ignore_patterns("__pycache__", "published-shape-seals.json", "README.md"),
        )
    for source, relative in COPIED_FILES.items():
        shutil.copy2(REPOSITORY_ROOT / source, destination / relative)


def _run_script(image: str) -> str:
    return f"""#!/bin/sh
# Serve the media tools over Streamable HTTP at http://127.0.0.1:{DEFAULT_HTTP_PORT}{HTTP_PATH}
#
#   ./run-media-mcp.sh /path/to/workspace
#
# The workspace directory must hold an `inputs/` folder with your videos, and must be writable:
# tools that produce media publish artifacts beneath it. Nothing is uploaded and nothing is
# downloaded — you read produced files from that directory yourself.
set -eu

WORKSPACE=${{1:?usage: run-media-mcp.sh <workspace directory containing inputs/>}}
PORT=${{PORT:-{DEFAULT_HTTP_PORT}}}
IMAGE=${{IMAGE:-{image}}}
# Every host:port a client will dial, matched exactly. Add your own if you reach the server by a
# container service name or a LAN address, or it answers 421.
ALLOWED_HOSTS=${{ALLOWED_HOSTS:-127.0.0.1:$PORT,localhost:$PORT}}

test -d "$WORKSPACE/inputs" || {{ echo "$WORKSPACE/inputs must exist" >&2; exit 2; }}

exec docker run --rm --name media-mcp \\
    --publish 127.0.0.1:"$PORT":"$PORT" \\
    --read-only --tmpfs /tmp:rw,size=256m \\
    --tmpfs /var/lib/media-mcp/source-staging:rw,size=2304m,mode=0700,uid=1000,gid=1000 \\
    --env MEDIA_MCP_SOURCE_STAGING_ROOT=/var/lib/media-mcp/source-staging \\
    --env MEDIA_MCP_WORKSPACE_ROOT=/workspace \\
    --env MEDIA_MCP_TRANSPORT=http \\
    --env MEDIA_MCP_HTTP_HOST=0.0.0.0 \\
    --env MEDIA_MCP_HTTP_PORT="$PORT" \\
    --env MEDIA_MCP_HTTP_ALLOWED_HOSTS="$ALLOWED_HOSTS" \\
    --volume "$WORKSPACE":/workspace:rw \\
    "$IMAGE" python -m media_mcp
"""


def _readme(image: str, tools: list[dict], image_tarball: str | None) -> str:
    names = "\n".join(f"- `{tool['name']}` — {tool['description']}" for tool in tools)
    pull = (
        f"Load the image from the tarball beside this file:\n\n```sh\ngunzip -c {image_tarball} | docker load\n```"
        if image_tarball
        else f"Pull the image:\n\n```sh\ndocker pull {image}\n```"
    )
    return f"""# Media Processing MCP Server — integration kit {VERSION}

Deterministic media inspection, transformation, and model-assisted analysis, as typed
[Model Context Protocol](https://modelcontextprotocol.io/) tools. You give it a video that is already
in a directory it serves; it answers precise questions about that video and cuts new media out of it,
returning integer-nanosecond timestamps and checksummed references.

**The container image is the product.** The tools run on GStreamer and DL Streamer inside it. There is
no library to install, no service to deploy beside it, and no database.

## Run it

{pull}

```sh
./run-media-mcp.sh /path/to/workspace     # workspace must contain inputs/ with your videos
```

The endpoint is `http://127.0.0.1:{DEFAULT_HTTP_PORT}{HTTP_PATH}`, Streamable HTTP, MCP. The server
prints the address, the host names it will answer, and the workspace it serves on stderr.

## Call it

**Call `list_workspace_inputs` first.** Every media tool takes a source as a `workspace://inputs/...`
URI plus that file's SHA-256, and verifies the digest before reading a byte. That listing is where the
digest comes from — copy its `uri` and `expected_sha256` straight into the next call's `source`. Do not
compute a digest yourself; an invented one is refused.

```python
from mcp import Client

async with Client("http://127.0.0.1:{DEFAULT_HTTP_PORT}{HTTP_PATH}", mode="legacy") as client:
    listing = (await client.call_tool("list_workspace_inputs", {{}})).structured_content
    source = {{k: listing["data"]["sources"][0][k] for k in ("uri", "expected_sha256")}}
    probe = await client.call_tool("probe_video", {{"source": source}})
```

Nothing passes a `workspace_id`: one server serves one workspace and addresses it without being told.

### The tools in this build

{names}

`tool-schemas.json` carries every tool's exact advertised request and result schema, read from a
running server rather than hand-written. `tool-api.md` explains what each one is for, in prose.
`error-codes.md` is the closed set of failure codes to branch on. `schemas/media-mcp/` holds the
sealed JSON Schema documents for the shapes that recur across results — identity, time, artifacts,
evidence, provenance, and errors.

## Four limits that are properties of this build, not of the API

1. **One media operation at a time.** A second concurrent call is refused immediately with retryable
   `CAPACITY_EXCEEDED` rather than queued. Parallelism is a question of how many processes you run.
   The refusal leaves your idempotency key free, so retrying the same call once the server is idle
   runs it.
2. **One workspace and one principal per process.** Identity is configuration and never a request
   field, so several concurrent users mean several processes, one workspace each.
3. **No authentication.** The bind address and the allowed host and origin lists are the entire access
   boundary. Keep it on loopback or put a gateway in front of it.
4. **The `Host` header is matched exactly, port included.** Reaching the server by any name other than
   `127.0.0.1:<port>` or `localhost:<port>` means listing that name in `ALLOWED_HOSTS`, or it answers
   `421`. This is the first thing that goes wrong in a container network.

## What it does not do

No upload and no download: a trusted component places files in the workspace and you read produced
artifacts back from it. No job API to submit and poll — work is bounded and a call is one request and
one response. No database, no search, no retrieval, and no single call that chains several tools. No
tool accepts a pipeline string, a model URL, a threshold, a credential, or a filesystem path.

Produced media never travels inside a reply. A tool that makes a file returns a
`workspace://artifacts/...` reference with its checksum, size, and the source range it covers, and the
bytes are in your workspace directory.

## Licensing

Apache-2.0, in `LICENSE`. Third-party terms are in `THIRD-PARTY-PROGRAMS`. **No model weights are
distributed here**, and the two model-backed tools are absent from this build unless a verified model
cache is mounted.

## Image reference

```
{image}
```
"""


def _save_image(image: str, destination: Path) -> str:
    """Write a gzipped `docker save` tarball, for a consumer with no registry access."""
    tarball = destination / "media-processing-mcp-server.tar.gz"
    print(f"saving {image} to {tarball.name}; this takes a while", file=sys.stderr)
    with tarball.open("wb") as sink:
        # pylint: disable=consider-using-with  # one pipeline of two processes, both waited on below
        save = subprocess.Popen(["docker", "save", image], stdout=subprocess.PIPE)
        gzip = subprocess.Popen(["gzip", "-1"], stdin=save.stdout, stdout=sink)
        assert save.stdout is not None
        save.stdout.close()
        if gzip.wait() != 0 or save.wait() != 0:
            raise SystemExit("docker save failed")
    return tarball.name


def build(image: str, output_root: Path, *, save_image: bool) -> Path:
    destination = output_root / f"media-mcp-kit-{VERSION}"
    if destination.exists():
        shutil.rmtree(destination)
    (destination / "schemas").mkdir(parents=True)
    _copy_trees(destination)
    _copy_documents(destination)

    tools = [asdict(tool) for tool in advertised_tools()]
    (destination / "tool-schemas.json").write_text(json.dumps(tools, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    script = destination / "run-media-mcp.sh"
    script.write_text(_run_script(image), encoding="utf-8")
    script.chmod(0o755)

    tarball = _save_image(image, destination) if save_image else None
    (destination / "README.md").write_text(_readme(image, tools, tarball), encoding="utf-8")
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=cast(str, __doc__).splitlines()[0])
    parser.add_argument(
        "--image",
        required=True,
        help="the image reference a consumer pulls, ideally pinned by digest",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=REPOSITORY_ROOT / "dist",
        help="where to write the kit directory (default: dist/)",
    )
    parser.add_argument(
        "--save-image",
        action="store_true",
        help="also write a gzipped docker save tarball, for a consumer with no registry",
    )
    arguments = parser.parse_args()
    destination = build(arguments.image, arguments.output_root, save_image=arguments.save_image)
    print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
