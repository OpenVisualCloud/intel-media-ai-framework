#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Apply schema.sql to an empty database and record its checksum, or confirm an earlier apply.
#
#   apply_schema.sh <schema.sql> [psql connection arguments...]
#
# schema.sql is a clean baseline, not a migration: it applies only to a database that does not hold
# its objects yet, and a schema change means recreating the database. So this script has exactly
# three outcomes:
#   - no recorded baseline: apply the file and record its sha256 in one transaction, so a database
#     already holding any of its objects is refused with nothing left behind;
#   - a recorded checksum equal to the file's: nothing to do;
#   - a recorded checksum that differs: stop, because the database must be recreated.
# Runs wherever bash, psql and sha256sum are, which includes the pgvector/pgvector image itself.
set -euo pipefail

if [[ $# -lt 1 || ! -f "$1" ]]; then
  echo "usage: $0 <schema.sql> [psql connection arguments...]" >&2
  exit 2
fi
schema="$1"
shift

checksum="$(sha256sum "${schema}" | cut -d' ' -f1)"
psql_args=(-X -q -v ON_ERROR_STOP=1 "$@")

has_baseline="$(psql "${psql_args[@]}" -tA -c "SELECT to_regclass('public.schema_baseline') IS NOT NULL")"

if [[ "${has_baseline}" == "t" ]]; then
  recorded="$(psql "${psql_args[@]}" -tA -c "SELECT string_agg(checksum, ',') FROM schema_baseline")"
  if [[ "${recorded}" == "${checksum}" ]]; then
    echo "schema ${checksum} already applied; nothing to do"
    exit 0
  fi
  echo "${schema} (sha256 ${checksum}) differs from the baseline this database was created with" \
    "(${recorded:-none recorded}). The schema applies only to an empty database: recreate the" \
    "database, then apply it again." >&2
  exit 4
fi

if ! psql "${psql_args[@]}" -1 -f "${schema}" \
    -c "INSERT INTO schema_baseline (checksum) VALUES ('${checksum}')"; then
  echo "Applying ${schema} failed and nothing was applied. If the error above names an object that" \
    "already exists, this database predates the recorded baseline: recreate the database, then" \
    "apply it again." >&2
  exit 5
fi
echo "schema ${checksum} applied"
