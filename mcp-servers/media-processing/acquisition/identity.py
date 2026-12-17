# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Which host user a container this repository starts writes as, and how that is decided.

One rule, two callers: the export and describe phases in `containers`, and `make serve-http`, which
reaches this module through `python -m acquisition.identity` because a recipe cannot import Python.
Both need the same answer for the same reason — files a container writes into a bound host directory
have to end up owned by the invoking user, so the host can read, move and delete them afterwards —
and the value that expresses that **inverts with the daemon's mode**, which is why it is detected here
rather than left to the operator.

The decision is pure and the daemon query is one call, deliberately: only one of the two branches can
be executed on any given host, so the branch this machine cannot run is covered by unit-testing the
decision directly.
"""

import os
import pwd
import subprocess  # nosec B404 - runs docker info with a fixed argv list, no shell
import sys

#: The escape hatch for an environment whose daemon mode cannot be read: an explicit `--user` value
#: that wins over detection, and over a detection that failed. Rarely needed — a remote daemon,
#: Docker-in-Docker and a userns-remapped rootful daemon are the cases that defeat the signal.
RUN_AS_VARIABLE = "RUN_AS"

#: How the daemon's own mode is read. `SecurityOptions` comes from the daemon; `.ClientInfo.Context`
#: is a caller-chosen label and a rootful context can be named `rootless`, so it is not evidence.
SECURITY_OPTIONS_FORMAT = "{{range .SecurityOptions}}{{println .}}{{end}}"
ROOTLESS_SECURITY_OPTION = "name=rootless"

#: The query starts no container, so a killed client leaves nothing behind. It is bounded anyway,
#: because an unreachable remote daemon would otherwise hang before anything was printed.
DAEMON_QUERY_TIMEOUT_SECONDS = 30


def daemon_is_rootless() -> bool | None:
    """Whether the daemon remaps the invoking user, or `None` when it could not be asked.

    One `docker info`, reading the daemon's own `SecurityOptions`. An unreadable answer — no daemon, a
    non-zero exit, an empty or unexpected field — is reported as unknown rather than as "not
    rootless", because those are different facts and only the decision below may act on the
    difference.
    """
    try:
        completed = subprocess.run(
            ["docker", "info", "--format", SECURITY_OPTIONS_FORMAT],
            check=False,
            capture_output=True,
            text=True,
            timeout=DAEMON_QUERY_TIMEOUT_SECONDS,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    if completed.returncode != 0 or not completed.stdout.split():
        return None
    return ROOTLESS_SECURITY_OPTION in completed.stdout.split()


def container_identity_argument(*, rootless: bool | None, override: str | None, uid: int, gid: int) -> str:
    """The `--user` value for a daemon in that mode — the whole decision, and no I/O.

    **The mapping inverts with the daemon's mode, and that is the durable fact here.** Our images run
    as an unprivileged user of their own, and what is wanted is always "write as the invoking user" —
    but what expresses that differs:

    - **Rootless.** The user namespace maps the invoking host user to container 0, so `--user 0:0`
      writes files that user owns. Measured on a rootless host: the image default and `--user
      1000:1000` both land on host subuid 100999, which owns nothing the operator does. The export
      dies with `[Errno 13] Permission denied: '/build-home/.virtualenvs'` and the server with the
      same error on `/workspace/artifacts`, a directory the operator owns at mode 0755. With `0:0`
      both write as uid 1000 — the export inside a `0700` host directory, so no permissive mode and no
      copy step are needed anywhere.
    - **Rootful.** The mapping is the identity, so the caller's own uid and gid land as the caller and
      `0:0` would leave root-owned files in the operator's tree.

    An explicit `override` wins over both, because detection cannot read every environment. An
    unknown mode is refused rather than guessed: one guess cannot write the bound directory at all and
    the other leaves files the operator may be unable to delete, so there is no safe default to fall
    back to — only a variable to name.
    """
    if override:
        return override
    if rootless is None:
        raise RuntimeError(
            "could not tell whether the Docker daemon is rootless, and the two modes need opposite "
            f"`--user` values: set {RUN_AS_VARIABLE}=0:0 for rootless, "
            f"{RUN_AS_VARIABLE}={uid}:{gid} for rootful"
        )
    return "0:0" if rootless else f"{uid}:{gid}"


def container_identity() -> str:
    """The decision, over this process's real inputs.

    An override short-circuits the query, so an operator whose daemon mode cannot be read is never
    blocked by a detection they have already answered.
    """
    override = os.environ.get(RUN_AS_VARIABLE) or None
    return container_identity_argument(
        rootless=None if override else daemon_is_rootless(),
        override=override,
        uid=os.getuid(),
        gid=login_gid(),
    )


def login_gid() -> int:
    """The invoking user's login group, rather than the process's current one.

    The current group is whatever the shell switched to: the installer re-runs itself under `sg docker`, which makes
    it the docker group, while a later login shell has the login group. Files the containers write would then be
    recorded under a different group on every other run, for no reason the operator chose. A user with no passwd
    entry (a container's arbitrary uid) keeps the current group.
    """
    try:
        return pwd.getpwuid(os.getuid()).pw_gid
    except KeyError:
        return os.getgid()


def main() -> int:
    """Print the `--user` value, for the Makefile recipes that build a `docker run` themselves.

    Failure goes to stderr with a non-zero status rather than to stdout, so a recipe that substitutes
    this cannot silently start a container with no `--user` at all.
    """
    try:
        print(container_identity())
    except RuntimeError as error:
        print(error, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
