# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The `direct` engine: fetch a committed document's files from their allowlisted origins.

It is the only engine that can carry a `content_hash` pin — an allowlisted origin checked at every
redirect, a recorded size and hash per file, an atomic rename — and giving that up for uniformity
would be a regression wherever a model is published as ready-made IR at a stable URL.
"""

import json
import os
import shutil
from http.client import HTTPMessage, HTTPResponse
from pathlib import Path
from typing import IO
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

from acquisition.verification import sha256_file, verify
from media_mcp.assets.admission import create_published_directory
from media_mcp.paths import PUBLISHED_FILE_MODE, contained_destination, contained_regular_file

#: Every origin a `direct` profile or a derivation's input may be fetched from, and every host a
#: redirect may lead to.
#:
#: - `storage.openvinotoolkit.org` serves the Open Model Zoo IR.
#: - `huggingface.co` serves a `resolve/<commit>/` URL. For a small file it answers with a
#:   relative 307 to its own `/api/resolve-cache/` path.
#: - `us.aws.cdn.hf.co` is where it 302s a large (Xet-backed) file.
#:
#: Both Hugging Face hops were measured on 2026-10-09. The CDN host is the one this network was sent
#: to. A machine sent to another regional host is refused by name, and admitting that host is a new
#: owner decision rather than a fix.
ALLOWED_HOSTS = {"storage.openvinotoolkit.org", "huggingface.co", "us.aws.cdn.hf.co"}


def _require_allowlisted(url: str, *, refusal: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in ALLOWED_HOSTS:
        raise RuntimeError(f"{refusal}: {url}")


class AllowlistedRedirects(HTTPRedirectHandler):
    """Check every redirect hop before following it, so an unlisted host is never contacted.

    The final-URL check in `acquire` would catch a chain that ends off the list. It cannot stop the
    request made to an intermediate hop on the way there, and this does.
    """

    def redirect_request(  # pylint: disable=too-many-arguments,too-many-positional-arguments  # the base handler's signature
        self,
        req: Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> Request | None:
        _require_allowlisted(newurl, refusal="unapproved model redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = build_opener(AllowlistedRedirects)


def urlopen(url: str, timeout: float) -> HTTPResponse:
    """Open `url` through an opener that refuses an unlisted redirect hop before it is followed."""
    return _OPENER.open(url, timeout=timeout)


def safe_destination(output_root: Path, relative_path: str) -> Path:
    return contained_destination(output_root, relative_path, kind="model")


def acquire(output_root: Path, manifest_path: Path) -> None:
    """Fetch the files of one committed document from their allowlisted origins.

    Committed URL, size and hash, the origin re-validated after any redirect, download to a temporary
    name, verify, then one atomic rename. Relative references resolve beside the document, which is
    where the vendored model-proc files live. A file already installed is verified rather than fetched
    again, which is what makes a second `prepare-models` a no-op.

    There is no verify-only mode here. `verification.verify_installed` is the offline mode, it covers
    both engines uniformly, and a second spelling of it on this one engine was reachable from nothing
    but a test.
    """
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    model_proc_spec = manifest.get("model_proc")
    if model_proc_spec is not None:
        model_proc = contained_regular_file(manifest_path.parent, model_proc_spec["path"], kind="model")
        if sha256_file(model_proc) != model_proc_spec["sha256"]:
            raise RuntimeError(f"checksum verification failed for {model_proc}")

    for file_spec in manifest["files"]:
        destination = safe_destination(output_root, file_spec["path"])
        if destination.is_file():
            verify(destination, **{key: file_spec[key] for key in ("size_bytes", "sha256")})
            print(f"verified {destination}")
            continue

        _require_allowlisted(file_spec["url"], refusal="unapproved model source")

        # Every level, including the cache root: a committed profile's files sit two directories
        # deep, and one intermediate left at the operator's umask is a permission denial inside the
        # container rather than here.
        create_published_directory(destination.parent)
        temporary = destination.with_suffix(destination.suffix + ".part")
        try:
            with urlopen(file_spec["url"], timeout=120) as response:
                _require_allowlisted(response.url, refusal="unapproved model redirect")
                with temporary.open("wb") as target:
                    shutil.copyfileobj(response, target)
                    # Before the rename, so the published name is never briefly unreadable to the
                    # container user, and on the descriptor so no other file can take its place.
                    os.fchmod(target.fileno(), PUBLISHED_FILE_MODE)
            verify(temporary, **{key: file_spec[key] for key in ("size_bytes", "sha256")})
            temporary.replace(destination)
            print(f"acquired {destination}")
        finally:
            temporary.unlink(missing_ok=True)


def download_verified(staging_root: Path, file_spec: dict) -> Path:
    """Fetch one file into the staging tree and verify it there. Nothing here is published.

    `file_spec` carries `url`, a staging-relative `path`, `size_bytes` and `sha256`. The origin is
    checked before the request and again on the final URL, and every redirect hop in between is
    checked by the opener. This is also how `derived_networks` fetches a derivation's inputs, so the
    two engines that fetch share one origin policy rather than two.
    """
    url = file_spec["url"]
    _require_allowlisted(url, refusal="unapproved model source")
    destination = contained_destination(staging_root, file_spec["path"], kind="model")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(url, timeout=120) as response:
        _require_allowlisted(response.url, refusal="unapproved model redirect")
        with destination.open("xb") as target:
            shutil.copyfileobj(response, target)
    verify(destination, **{key: file_spec[key] for key in ("size_bytes", "sha256")})
    print(f"fetched {file_spec['path']}")
    return destination
