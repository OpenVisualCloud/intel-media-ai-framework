# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Apply sql/schema.sql the way every deployment does: through sql/apply_schema.sh, run inside the
database container with that image's own bash, psql and sha256sum, so the fixtures exercise the same
apply path the Compose stack uses rather than a Python copy of it.

Imported as a plain module (pytest puts this directory on sys.path, since it has no __init__.py).
"""

import io
import tarfile
from pathlib import Path

SQL_DIR = Path(__file__).parents[1] / "sql"
SCHEMA_SQL = SQL_DIR / "schema.sql"
APPLY_SCRIPT = SQL_DIR / "apply_schema.sh"
REMOTE_DIR = "/schema"


def install(container, extra_files: dict[str, bytes] | None = None) -> None:
    """Copy the apply script, the schema, and any extra files into REMOTE_DIR in the container."""
    files = {
        APPLY_SCRIPT.name: APPLY_SCRIPT.read_bytes(),
        SCHEMA_SQL.name: SCHEMA_SQL.read_bytes(),
        **(extra_files or {}),
    }
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w") as tar:
        for name, content in files.items():
            info = tarfile.TarInfo(f"{REMOTE_DIR.strip('/')}/{name}")
            info.size = len(content)
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(content))
    container.get_wrapped_container().put_archive("/", archive.getvalue())


def apply(container, database: str, schema_name: str = SCHEMA_SQL.name) -> tuple[int, str]:
    """Run the apply script against one database in the container. Returns its exit code and its
    combined output."""
    result = container.exec(
        [
            "bash",
            f"{REMOTE_DIR}/{APPLY_SCRIPT.name}",
            f"{REMOTE_DIR}/{schema_name}",
            "-U",
            container.username,
            "-d",
            database,
        ]
    )
    return result.exit_code, result.output.decode()


def psql(container, database: str, sql: str) -> tuple[int, str]:
    result = container.exec(
        [
            "psql",
            "-X",
            "-v",
            "ON_ERROR_STOP=1",
            "-tA",
            "-U",
            container.username,
            "-d",
            database,
            "-c",
            sql,
        ]
    )
    return result.exit_code, result.output.decode()
