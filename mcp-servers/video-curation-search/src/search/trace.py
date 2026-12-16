# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The records read tools leave behind (sql/schema.sql).

search_trace records every search call: the raw query, a normalized spec of its parameters, how many
candidates each phase produced, each returned moment by (content_id, chunk_id) with its per-leg,
retrieval and rerank scores and its classification, the embedding and reranker models behind the
query, the access-policy decision, and, when a search narrowed to one asset found nothing, whether
another tenant holds it. read_audit records every retrieve_evidence, get_index_state and
create_text_embedding call: what it was asked for and what it exposed, and, when it found nothing,
whether the content exists under another tenant.

Both fail closed: a record that cannot be written is raised as RecordNotWritten, and the tool returns
that error instead of a result nobody could later account for.
"""

import json

from fastmcp.exceptions import ToolError

_INSERT_TRACE_SQL = """
INSERT INTO search_trace (
    tenant, job_id, query_text, normalized_spec, candidate_counts, results, models, policy_decisions,
    exists_in_other_tenant
)
VALUES (
    %(tenant)s, %(job_id)s, %(query_text)s, %(normalized_spec)s, %(candidate_counts)s, %(results)s,
    %(models)s, %(policy_decisions)s, %(exists_in_other_tenant)s
)
RETURNING trace_id;
"""

_INSERT_READ_AUDIT_SQL = """
INSERT INTO read_audit (
    tool, tenant, job_id, source_id, request, exposed, allowed_classifications,
    classification_filter_source, exists_in_other_tenant
)
VALUES (
    %(tool)s, %(tenant)s, %(job_id)s, %(source_id)s, %(request)s, %(exposed)s,
    %(allowed_classifications)s, %(classification_filter_source)s, %(exists_in_other_tenant)s
)
RETURNING audit_id;
"""

_EXISTS_IN_OTHER_TENANT_SQL = """
SELECT (%(source_id)s::text IS NOT NULL AND EXISTS (
            SELECT 1 FROM source_asset WHERE source_id = %(source_id)s AND tenant <> %(tenant)s))
    OR (%(job_id)s::text IS NOT NULL AND EXISTS (
            SELECT 1 FROM indexing_record WHERE job_id = %(job_id)s AND tenant <> %(tenant)s));
"""


class RecordNotWritten(ToolError, RuntimeError):
    """A trace or audit record a read tool must leave could not be written, so the tool's result is
    withheld. A ToolError, so its message reaches the caller although the server masks error details."""


# Keyword-only: one argument per column of the trace row.
async def log_search(  # pylint: disable=too-many-arguments
    conn,
    *,
    tenant: str,
    query_text: str,
    normalized_spec: dict,
    candidate_counts: dict,
    results: list[dict],
    models: dict,
    policy_decisions: dict,
    job_id: str | None = None,
    missing_content_id: str | None = None,
) -> str:
    """Record one search and commit it. missing_content_id is the asset a search was narrowed to
    when it returned nothing; only then is another tenant asked about, and only about the content,
    since a search does not filter by job."""
    try:
        async with conn.cursor() as cur:
            exists_in_other_tenant = None
            if missing_content_id is not None:
                await cur.execute(
                    _EXISTS_IN_OTHER_TENANT_SQL,
                    {
                        "tenant": tenant,
                        "source_id": missing_content_id,
                        "job_id": None,
                    },
                )
                (exists_in_other_tenant,) = await cur.fetchone()
            await cur.execute(
                _INSERT_TRACE_SQL,
                {
                    "tenant": tenant,
                    "job_id": job_id,
                    "query_text": query_text,
                    "normalized_spec": json.dumps(normalized_spec, default=str),
                    "candidate_counts": json.dumps(candidate_counts, default=str),
                    "results": json.dumps(results, default=str),
                    "models": json.dumps(models, default=str),
                    "policy_decisions": json.dumps(policy_decisions, default=str),
                    "exists_in_other_tenant": exists_in_other_tenant,
                },
            )
            trace_id = str((await cur.fetchone())[0])
        await conn.commit()
    except BaseException:
        await conn.rollback()
        raise
    return trace_id


# Keyword-only: one argument per column of the audit row.
async def log_read(  # pylint: disable=too-many-arguments
    conn,
    *,
    tool: str,
    tenant: str,
    job_id: str | None,
    source_id: str | None,
    request: dict,
    exposed: list[str],
    found: bool,
    allowed_classifications: list[str] | None = None,
    classification_filter_source: str | None = None,
) -> str:
    """Record one read call in the transaction of the read it describes, on the caller's connection;
    the connection's own commit makes both durable before the caller returns anything. Only a call
    that found nothing checks whether the content or job exists under another tenant."""
    async with conn.cursor() as cur:
        exists_in_other_tenant = None
        if not found:
            await cur.execute(
                _EXISTS_IN_OTHER_TENANT_SQL,
                {
                    "tenant": tenant,
                    "source_id": source_id,
                    "job_id": job_id,
                },
            )
            (exists_in_other_tenant,) = await cur.fetchone()
        await cur.execute(
            _INSERT_READ_AUDIT_SQL,
            {
                "tool": tool,
                "tenant": tenant,
                "job_id": job_id,
                "source_id": source_id,
                "request": json.dumps(request),
                "exposed": json.dumps(exposed),
                "allowed_classifications": allowed_classifications,
                "classification_filter_source": classification_filter_source,
                "exists_in_other_tenant": exists_in_other_tenant,
            },
        )
        return str((await cur.fetchone())[0])
