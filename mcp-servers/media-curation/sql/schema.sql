-- Schema for media-curation, a clean baseline for a database that holds no `curation` schema yet.
-- The server applies it at startup in one transaction and records its sha256 in
-- curation.schema_baseline; a recorded checksum that differs stops the server, because a schema
-- change means dropping the `curation` schema and letting it be recreated. It lives in its own
-- schema so it shares a PostgreSQL database with video-curation-search without touching its tables.
--
-- A job holds bookkeeping only: what was asked, how far it got and what failed. Every derived
-- caption, detection and transcript lives in the search index, never here.

CREATE SCHEMA curation;

CREATE TABLE curation.schema_baseline (
    checksum   TEXT PRIMARY KEY,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE curation.job (
    job_id           TEXT PRIMARY KEY,
    tenant           TEXT NOT NULL,
    classification   TEXT NOT NULL
                     CHECK (classification IN ('public', 'internal', 'confidential', 'restricted')),
    source_uri       TEXT NOT NULL,
    source_sha256    TEXT NOT NULL,
    plan             JSONB NOT NULL,
    plan_hash        TEXT NOT NULL,
    status           TEXT NOT NULL
                     CHECK (status IN ('queued', 'running', 'succeeded', 'partial', 'failed',
                                       'cancelled')),
    cancel_requested BOOLEAN NOT NULL DEFAULT FALSE,
    content_id       TEXT,
    duration_ns      BIGINT,
    -- Per stage, the number of units the job will run, known once the source is probed.
    totals           JSONB NOT NULL DEFAULT '{}'::jsonb,
    completed_units  TEXT[] NOT NULL DEFAULT '{}',
    indexed          INTEGER NOT NULL DEFAULT 0,
    skipped          INTEGER NOT NULL DEFAULT 0,
    failed           INTEGER NOT NULL DEFAULT 0,
    -- The first failures in full, up to the server's configured cap; error_count counts them all.
    errors           JSONB NOT NULL DEFAULT '[]'::jsonb,
    error_count      INTEGER NOT NULL DEFAULT 0,
    -- Every failure counted by "<stage>:<code>", so a kind that falls beyond the cap above is still
    -- visible.
    error_kinds      JSONB NOT NULL DEFAULT '{}'::jsonb,
    warnings         JSONB NOT NULL DEFAULT '[]'::jsonb,
    fatal_error      JSONB,
    lease_owner      TEXT,
    lease_until      TIMESTAMPTZ,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    started_at       TIMESTAMPTZ,
    updated_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    finished_at      TIMESTAMPTZ,
    CHECK ((status IN ('queued', 'running')) = (finished_at IS NULL))
);

-- At most one active job per asset, plan and classification within a tenant, so a repeated start
-- joins the job already doing that work.
CREATE UNIQUE INDEX job_active_dedup_idx
    ON curation.job (tenant, source_sha256, plan_hash, classification)
    WHERE status IN ('queued', 'running');

CREATE INDEX job_claim_idx ON curation.job (created_at) WHERE status IN ('queued', 'running');
