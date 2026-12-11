-- Schema for video-curation-search, written as a clean baseline for an empty database. It is not a
-- migration and holds no upgrade code: sql/apply_schema.sh applies it once, in one transaction, and
-- records its sha256 in schema_baseline. A database already holding any of these objects is refused,
-- and a schema change means recreating the database.
--
-- Tenant is part of every key. The same source bytes indexed by two tenants are independent assets,
-- artifacts and moments, and every child row references its parents through (tenant, ...) composite
-- foreign keys, so no row can point at another tenant's records. Tenant columns have no default: a
-- write that does not name its tenant fails instead of landing in a shared one.

-- Extensions belong to the database rather than to this schema, and may already be installed.
CREATE EXTENSION IF NOT EXISTS vector;
-- Lets a GiST index mix plain equality columns (tenant, source_id) with a range column (time_span),
-- which fusion_chunk_source_time_idx below needs.
CREATE EXTENSION IF NOT EXISTS btree_gist;

-- ---------------------------------------------------------------------------
-- schema_baseline: the checksum of the schema.sql this database was created from, written by
-- apply_schema.sh in the same transaction that applied the file.
-- ---------------------------------------------------------------------------
CREATE TABLE schema_baseline (
    checksum   TEXT PRIMARY KEY,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- ---------------------------------------------------------------------------
-- tenant_embedding_profile: the embedding model a tenant selected. No row means the deployment
-- default (EMBEDDING_MODEL). Only the model is the selection; its revision and dimension are what the
-- deployment states it serves, so vector_namespace records the namespace at selection time and is not
-- read back. A selection is accepted only while the tenant holds no moments.
-- ---------------------------------------------------------------------------
CREATE TABLE tenant_embedding_profile (
    tenant            TEXT PRIMARY KEY,
    model             TEXT NOT NULL CHECK (char_length(model) BETWEEN 1 AND 256),
    vector_namespace  TEXT NOT NULL,
    job_id            TEXT CHECK (char_length(job_id) BETWEEN 1 AND 256),
    selected_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- ---------------------------------------------------------------------------
-- embedding_selection_record: one row per select_embedding_model call that changed a tenant's model,
-- written in the transaction that changed it. previous_model is the model in effect before, the
-- deployment default when the tenant had selected none.
-- ---------------------------------------------------------------------------
CREATE TABLE embedding_selection_record (
    record_id         UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant            TEXT NOT NULL,
    model             TEXT NOT NULL,
    previous_model    TEXT NOT NULL,
    vector_namespace  TEXT NOT NULL,
    job_id            TEXT CHECK (char_length(job_id) BETWEEN 1 AND 256),
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX embedding_selection_record_tenant_idx ON embedding_selection_record (tenant, created_at);

-- ---------------------------------------------------------------------------
-- reindex_run: one row per re-embedding run of one tenant onto one vector namespace. No background
-- worker runs in this stack: each reindex call advances the tenant's open run synchronously, and the
-- row carries the run's cursor and running totals between calls.
-- ---------------------------------------------------------------------------
CREATE TABLE reindex_run (
    run_id            BIGSERIAL PRIMARY KEY,
    tenant            TEXT NOT NULL,
    job_id            TEXT CHECK (char_length(job_id) BETWEEN 1 AND 256),  -- the opening call's job, as given
    target_namespace  TEXT NOT NULL,
    status            TEXT NOT NULL DEFAULT 'running'
                      CHECK (status IN ('running', 'completed', 'completed_with_errors', 'superseded')),
    cursor_chunk_id   BIGINT NOT NULL DEFAULT 0,   -- the highest chunk_id a call of this run has claimed
    total_chunks      INT NOT NULL DEFAULT 0,
    processed_chunks  INT NOT NULL DEFAULT 0,
    skipped_chunks    INT NOT NULL DEFAULT 0,      -- replaced or deleted while being re-embedded
    failed_chunks     INT NOT NULL DEFAULT 0,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (tenant, run_id)
);

CREATE INDEX reindex_run_tenant_idx ON reindex_run (tenant, created_at DESC);
-- Concurrent calls for one tenant share its run instead of re-embedding the same rows twice.
CREATE UNIQUE INDEX reindex_run_one_running_idx ON reindex_run (tenant) WHERE status = 'running';

-- ---------------------------------------------------------------------------
-- reindex_call: one row per reindex call, with the caller's job and the call's own counts. Written
-- in the transaction that opens or resumes the run, so a call whose row cannot be written claims
-- nothing; each outcome is counted here in the transaction that counts it on the run. status is the
-- run's status when the call finished, null for a call that ended early.
-- ---------------------------------------------------------------------------
CREATE TABLE reindex_call (
    call_id           BIGSERIAL PRIMARY KEY,
    tenant            TEXT NOT NULL,
    run_id            BIGINT NOT NULL,
    job_id            TEXT CHECK (char_length(job_id) BETWEEN 1 AND 256),
    total_chunks      INT NOT NULL DEFAULT 0,
    processed_chunks  INT NOT NULL DEFAULT 0,
    skipped_chunks    INT NOT NULL DEFAULT 0,
    failed_chunks     INT NOT NULL DEFAULT 0,
    status            TEXT
                      CHECK (status IN ('running', 'completed', 'completed_with_errors', 'superseded')),
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    finished_at       TIMESTAMPTZ,
    FOREIGN KEY (tenant, run_id) REFERENCES reindex_run (tenant, run_id)
);

CREATE INDEX reindex_call_run_idx ON reindex_call (run_id);
CREATE INDEX reindex_call_job_idx ON reindex_call (tenant, job_id, created_at) WHERE job_id IS NOT NULL;

-- ---------------------------------------------------------------------------
-- source_asset: one row per upstream source per tenant, with the one classification every moment of
-- it carries. Indexing never changes a stored classification; reclassifying is delete and re-index.
-- ---------------------------------------------------------------------------
CREATE TABLE source_asset (
    tenant         TEXT NOT NULL,
    source_id      TEXT NOT NULL,                 -- upstream source identity
    uri            TEXT,                          -- e.g. workspace://inputs/<name>
    sha256         TEXT,
    size_bytes     BIGINT,
    duration_ns    BIGINT,
    classification TEXT NOT NULL
                   CHECK (classification IN ('public', 'internal', 'confidential', 'restricted')),
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tenant, source_id),
    -- The target of fusion_chunk's classification-carrying foreign key, which keeps every moment's
    -- copy equal to its asset's label.
    UNIQUE (tenant, source_id, classification)
);

-- ---------------------------------------------------------------------------
-- artifact: one row per upstream artifact (frame/crop/thumbnail/audio) per tenant, never the bytes.
-- ---------------------------------------------------------------------------
CREATE TABLE artifact (
    tenant         TEXT NOT NULL,
    artifact_id    TEXT NOT NULL,
    source_id      TEXT NOT NULL,
    kind           TEXT NOT NULL CHECK (kind IN ('frame', 'crop', 'thumbnail', 'audio')),
    uri            TEXT NOT NULL,
    sha256         TEXT,
    source_range   INT8RANGE,                     -- half-open [start_ns, end_ns) on the source timeline
    source_pts_ns  BIGINT,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tenant, artifact_id),
    FOREIGN KEY (tenant, source_id) REFERENCES source_asset (tenant, source_id) ON DELETE CASCADE
);

CREATE INDEX artifact_source_idx ON artifact (tenant, source_id, kind);

-- ---------------------------------------------------------------------------
-- fusion_chunk: the searchable unit - fused text + embedding. One row per sampled frame
-- (video_frame), per detected event (video_event), or per ASR transcript segment
-- (transcript_segment, time-ranged on the segment's own source_range independent of frame sampling).
-- ---------------------------------------------------------------------------
CREATE TABLE fusion_chunk (
    chunk_id          BIGSERIAL PRIMARY KEY,
    tenant            TEXT NOT NULL,
    source_id         TEXT NOT NULL,
    chunk_key         TEXT NOT NULL,               -- upstream identity: frame:<frame_id>, event:<event_id>, segment:<audio_artifact_id>:<transcription fingerprint>:<segment_id>
    classification    TEXT NOT NULL                -- a copy of source_asset.classification, for filtering
                      CHECK (classification IN ('public', 'internal', 'confidential', 'restricted')),
    source_type       TEXT NOT NULL CHECK (source_type IN ('video_frame', 'video_event', 'transcript_segment')),
    time_span         INT8RANGE NOT NULL,
    fused_text        TEXT NOT NULL,
    fts               TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', fused_text)) STORED,
    embedding         VECTOR(1024),
    -- The embedding configuration the vector was built with, present on every row that has been
    -- embedded. vector_namespace is model@revision@dim, so a row needing reindex is one outside the
    -- current namespace.
    vector_namespace  TEXT,
    embed_model       TEXT,                        -- bare model name, e.g. "BAAI/bge-large-en-v1.5"
    embed_model_revision TEXT,                     -- NULL when the deployment pins none
    embed_dim         INT,
    embed_query_prefix TEXT,
    embed_document_prefix TEXT,
    embed_max_input_words INT,                     -- the input length a rejected text is cut back to
    embed_status      TEXT NOT NULL DEFAULT 'pending' CHECK (embed_status IN ('pending', 'embedded', 'stale')),
    index_version     INT NOT NULL DEFAULT 1,      -- the fusion pipeline revision that built fused_text
    artifact_refs     JSONB NOT NULL DEFAULT '[]'::jsonb,  -- convenience cache for evidence lookups
    -- The upstream tool contract behind each part of the moment, keyed by tool name, e.g.
    -- {"sample_frames": "sample_frames@0.1.0", "caption_image": "caption_image@0.1.0"}.
    tool_contracts    JSONB NOT NULL DEFAULT '{}'::jsonb CHECK (jsonb_typeof(tool_contracts) = 'object'),
    language          TEXT,                        -- a transcript segment's reported language
    discontinuity     BOOLEAN NOT NULL DEFAULT false, -- upstream measured a timeline break inside time_span
    job_id            TEXT CHECK (char_length(job_id) BETWEEN 1 AND 256),  -- the caller's job, as given
    reproducibility   TEXT NOT NULL DEFAULT 'model_bound',
    descriptor        JSONB NOT NULL DEFAULT '{}'::jsonb,  -- fuse.py's full per-shape provenance dict
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (tenant, source_id, chunk_key),
    -- The target of the child tables' (tenant, chunk_id) foreign keys.
    UNIQUE (tenant, chunk_id),
    FOREIGN KEY (tenant, source_id, classification)
        REFERENCES source_asset (tenant, source_id, classification) ON DELETE CASCADE,
    -- fuse.fuse_chunk validates this before insert; this is the same invariant for any other writer.
    CONSTRAINT fusion_chunk_nonempty_time_span CHECK (NOT isempty(time_span)),
    -- A row counted as embedded must carry the vector it was embedded to, or it would be reported as
    -- indexed yet be invisible to search.
    CONSTRAINT fusion_chunk_embedded_has_vector CHECK (embed_status <> 'embedded' OR embedding IS NOT NULL),
    -- A vector is only comparable to others built the same way, so none is stored without the
    -- configuration that built it.
    CONSTRAINT fusion_chunk_vector_has_configuration CHECK (
        embedding IS NULL OR (
            vector_namespace IS NOT NULL AND embed_model IS NOT NULL AND embed_dim IS NOT NULL
            AND embed_query_prefix IS NOT NULL AND embed_document_prefix IS NOT NULL
            AND embed_max_input_words IS NOT NULL
        )
    )
);

-- One HNSW index across tenants and namespaces, filtered by tenant and the tenant's current
-- vector_namespace at query time. Each tenant selects its model and the operator configures revisions,
-- so a namespace is not known when this file is written; rows a reindex run has not reached yet stay in the index but no search returns them
-- until they are re-embedded into the current namespace.
CREATE INDEX fusion_chunk_embedding_idx
    ON fusion_chunk USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
CREATE INDEX fusion_chunk_fts_idx ON fusion_chunk USING gin (fts);
-- Finds the moments built from a given upstream contract: tool_contracts @> '{"caption_image": "..."}'.
CREATE INDEX fusion_chunk_tool_contracts_idx ON fusion_chunk USING gin (tool_contracts jsonb_path_ops);
CREATE INDEX fusion_chunk_job_idx ON fusion_chunk (tenant, job_id) WHERE job_id IS NOT NULL;
-- Every time_span overlap query in retrieve.py also filters by tenant and source_id in the same WHERE
-- clause, so one composite index serves all three predicates in one scan.
CREATE INDEX fusion_chunk_source_time_idx ON fusion_chunk USING gist (tenant, source_id, time_span);

-- Serves reindex's claims past a run's cursor once the run has marked its rows 'stale': a partial
-- index only ever holds the rows still waiting to be re-embedded.
CREATE INDEX fusion_chunk_reindex_idx ON fusion_chunk (tenant, chunk_id) WHERE embed_status = 'stale';

-- ---------------------------------------------------------------------------
-- text_observation: one row per individual caption observation behind a moment. Relational only:
-- search embeds and queries the fused moment, not these rows.
-- ---------------------------------------------------------------------------
CREATE TABLE text_observation (
    observation_pk  BIGSERIAL PRIMARY KEY,
    tenant          TEXT NOT NULL,
    source_id       TEXT NOT NULL,
    chunk_id        BIGINT,
    artifact_id     TEXT,
    modality        TEXT NOT NULL CHECK (modality IN
                        ('scene_caption', 'entity_caption', 'vlm_caption', 'summary')),
    content         TEXT NOT NULL,
    confidence      REAL,
    region          JSONB,                          -- evidence/bbox/segments, whatever the modality carries
    source_range    INT8RANGE,
    model           TEXT,                           -- caption model, write-once at ingest
    model_revision  TEXT,
    model_profile   TEXT,
    prompt_profile  TEXT,
    tool_contract   TEXT,
    idempotency_key TEXT,
    local_id        TEXT NOT NULL,                  -- stable per-observation key, unique within (source, chunk, modality)
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT text_observation_local_id_key UNIQUE (tenant, source_id, chunk_id, modality, local_id),
    -- The target of detection's (tenant, entity_caption_pk) foreign key.
    UNIQUE (tenant, observation_pk),
    FOREIGN KEY (tenant, source_id) REFERENCES source_asset (tenant, source_id) ON DELETE CASCADE,
    FOREIGN KEY (tenant, chunk_id) REFERENCES fusion_chunk (tenant, chunk_id) ON DELETE CASCADE,
    FOREIGN KEY (tenant, artifact_id) REFERENCES artifact (tenant, artifact_id)
        ON DELETE SET NULL (artifact_id)
);

CREATE INDEX text_observation_source_range_idx ON text_observation USING gist (source_range);
CREATE INDEX text_observation_chunk_idx ON text_observation (tenant, chunk_id);
CREATE INDEX text_observation_artifact_idx ON text_observation (tenant, artifact_id);

-- The table-level UNIQUE includes chunk_id, which never dedupes NULLs against each other, so source-
-- scoped observations (chunk_id NULL) get their own one-row-per-(source, modality, local_id) index.
CREATE UNIQUE INDEX text_observation_source_scoped_uidx
    ON text_observation (tenant, source_id, modality, local_id) WHERE chunk_id IS NULL;

-- ---------------------------------------------------------------------------
-- detection: one row per detect_objects box, relational-only (never embedded).
-- ---------------------------------------------------------------------------
CREATE TABLE detection (
    detection_pk              BIGSERIAL PRIMARY KEY,
    tenant                    TEXT NOT NULL,
    chunk_id                  BIGINT,
    frame_artifact_id         TEXT,
    crop_artifact_id          TEXT,
    entity_caption_pk         BIGINT,
    detection_id              TEXT,
    label                     TEXT NOT NULL,
    confidence                REAL,
    box                       JSONB,
    detection_profile_id      TEXT,
    detection_profile_version INT,
    created_at                TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    FOREIGN KEY (tenant, chunk_id) REFERENCES fusion_chunk (tenant, chunk_id) ON DELETE CASCADE,
    FOREIGN KEY (tenant, frame_artifact_id) REFERENCES artifact (tenant, artifact_id) ON DELETE CASCADE,
    FOREIGN KEY (tenant, crop_artifact_id) REFERENCES artifact (tenant, artifact_id)
        ON DELETE SET NULL (crop_artifact_id),
    FOREIGN KEY (tenant, entity_caption_pk) REFERENCES text_observation (tenant, observation_pk)
        ON DELETE SET NULL (entity_caption_pk)
);

CREATE INDEX detection_chunk_idx ON detection (tenant, chunk_id);
CREATE INDEX detection_frame_artifact_idx ON detection (tenant, frame_artifact_id);
CREATE INDEX detection_crop_artifact_idx ON detection (tenant, crop_artifact_id);
CREATE INDEX detection_entity_caption_idx ON detection (tenant, entity_caption_pk);

-- Upstream numbers detections per image, so within a moment a detection is the image it was found in
-- (a frame moment's frame, an event moment's thumbnail) plus its detection_id.
CREATE UNIQUE INDEX detection_chunk_frame_detection_uidx
    ON detection (chunk_id, frame_artifact_id, detection_id);

-- ---------------------------------------------------------------------------
-- video_event: one row per detect_video_events typed event.
-- ---------------------------------------------------------------------------
CREATE TABLE video_event (
    event_pk                BIGSERIAL PRIMARY KEY,
    tenant                  TEXT NOT NULL,
    source_id               TEXT NOT NULL,
    chunk_id                BIGINT,
    event_type              TEXT,
    event_taxonomy          TEXT,
    event_taxonomy_version  TEXT,
    confidence              REAL,
    source_pts_ns           BIGINT,
    thumbnail_artifact_id   TEXT,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    FOREIGN KEY (tenant, source_id) REFERENCES source_asset (tenant, source_id) ON DELETE CASCADE,
    -- An event row describes its moment and nothing else, so it goes with that moment.
    FOREIGN KEY (tenant, chunk_id) REFERENCES fusion_chunk (tenant, chunk_id) ON DELETE CASCADE,
    FOREIGN KEY (tenant, thumbnail_artifact_id) REFERENCES artifact (tenant, artifact_id)
        ON DELETE SET NULL (thumbnail_artifact_id)
);

CREATE INDEX video_event_source_idx ON video_event (tenant, source_id);
-- An event moment has exactly one event behind it; re-indexing the moment replaces that row.
CREATE UNIQUE INDEX video_event_chunk_uidx ON video_event (chunk_id);
CREATE INDEX video_event_thumbnail_artifact_idx ON video_event (tenant, thumbnail_artifact_id);

-- ---------------------------------------------------------------------------
-- indexing_record: one row per index_chunk call. It is written before any moment and each moment's
-- outcome is counted in that moment's own transaction, so the record never claims a moment the index
-- does not hold. reason_codes counts the skipped and failed bundles by reason code; outcomes lists
-- each bundle's outcome as the call reported it (bundle position, content_id and chunk_id when a key
-- was derived, status, reason_code), in the order each was decided.
-- ---------------------------------------------------------------------------
CREATE TABLE indexing_record (
    record_id     UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant        TEXT NOT NULL,
    job_id        TEXT CHECK (char_length(job_id) BETWEEN 1 AND 256),
    classification TEXT NOT NULL
                  CHECK (classification IN ('public', 'internal', 'confidential', 'restricted')),
    bundle_count  INT NOT NULL CHECK (bundle_count > 0),
    indexed       INT NOT NULL DEFAULT 0,
    skipped       INT NOT NULL DEFAULT 0,
    failed        INT NOT NULL DEFAULT 0,
    reason_codes  JSONB NOT NULL DEFAULT '{}'::jsonb,
    outcomes      JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT indexing_record_counts_fit CHECK (indexed + skipped + failed <= bundle_count),
    CONSTRAINT indexing_record_outcomes_fit CHECK (
        jsonb_typeof(outcomes) = 'array' AND jsonb_array_length(outcomes) <= bundle_count
    )
);

CREATE INDEX indexing_record_job_idx ON indexing_record (tenant, job_id, created_at)
    WHERE job_id IS NOT NULL;

-- ---------------------------------------------------------------------------
-- deletion_record: one row per delete_content or clear_index call, written in the same transaction as
-- the deletes it records, so a deletion that cannot be recorded does not happen. scope is 'asset' for
-- delete_content, naming its source_id, and 'tenant' for clear_index, naming none. deleted counts the
-- rows removed per table. exists_in_other_tenant is set only when an asset deletion matched nothing in
-- the caller's tenant, and is never returned to the caller.
-- ---------------------------------------------------------------------------
CREATE TABLE deletion_record (
    record_id     UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant        TEXT NOT NULL,
    scope         TEXT NOT NULL CHECK (scope IN ('asset', 'tenant')),
    source_id     TEXT,
    source_type   TEXT CHECK (source_type IN ('video_frame', 'video_event', 'transcript_segment')),
    job_id        TEXT CHECK (char_length(job_id) BETWEEN 1 AND 256),
    deleted       JSONB NOT NULL CHECK (jsonb_typeof(deleted) = 'object'),
    exists_in_other_tenant BOOLEAN,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT deletion_record_scope_names_its_target CHECK (
        (scope = 'asset' AND source_id IS NOT NULL)
        OR (scope = 'tenant' AND source_id IS NULL AND source_type IS NULL
            AND exists_in_other_tenant IS NULL)
    )
);

CREATE INDEX deletion_record_source_idx ON deletion_record (tenant, source_id, created_at);
CREATE INDEX deletion_record_job_idx ON deletion_record (tenant, job_id, created_at)
    WHERE job_id IS NOT NULL;

-- ---------------------------------------------------------------------------
-- search_trace: one row per search call. normalized_spec holds the request's parameters,
-- candidate_counts what each retrieval and ranking phase produced, results each returned moment by
-- (content_id, chunk_id) with its scores and classification, models the embedding and reranker
-- configuration behind the query, and policy_decisions the access-policy decision the results carry
-- and the reranker's outcome. exists_in_other_tenant is set only when a search narrowed to one
-- content_id returned nothing, and is never returned to the caller. A search whose trace cannot be
-- written returns an error instead of its results. Traces older than SEARCH_TRACE_RETENTION_DAYS are
-- deleted only by the operator-run purge (search.purge_traces), across tenants, by created_at.
-- ---------------------------------------------------------------------------
CREATE TABLE search_trace (
    trace_id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant            TEXT NOT NULL,
    job_id            TEXT CHECK (char_length(job_id) BETWEEN 1 AND 256),
    query_text        TEXT NOT NULL,
    normalized_spec   JSONB NOT NULL CHECK (jsonb_typeof(normalized_spec) = 'object'),
    candidate_counts  JSONB NOT NULL CHECK (jsonb_typeof(candidate_counts) = 'object'),
    results           JSONB NOT NULL CHECK (jsonb_typeof(results) = 'array'),
    models            JSONB NOT NULL CHECK (jsonb_typeof(models) = 'object'),
    policy_decisions  JSONB NOT NULL CHECK (jsonb_typeof(policy_decisions) = 'object'),
    exists_in_other_tenant BOOLEAN,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX search_trace_tenant_created_idx ON search_trace (tenant, created_at DESC);
CREATE INDEX search_trace_job_idx ON search_trace (tenant, job_id, created_at)
    WHERE job_id IS NOT NULL;
CREATE INDEX search_trace_created_idx ON search_trace (created_at);

-- ---------------------------------------------------------------------------
-- read_audit: one row per retrieve_evidence, get_index_state or create_text_embedding call, recording
-- what the call exposed. A call whose row cannot be written returns an error instead of its result.
-- exposed lists the chunk keys a retrieve_evidence call returned, or the source_ids a get_index_state
-- call reported moments for; a create_text_embedding call exposes no index content, and its request
-- keeps a digest and length of the text, never the text. exists_in_other_tenant is set only when the call found nothing in the caller's tenant,
-- and is never returned to the caller.
-- ---------------------------------------------------------------------------
CREATE TABLE read_audit (
    audit_id      UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tool          TEXT NOT NULL
                  CHECK (tool IN ('retrieve_evidence', 'get_index_state', 'create_text_embedding')),
    tenant        TEXT NOT NULL,
    job_id        TEXT CHECK (char_length(job_id) BETWEEN 1 AND 256),
    source_id     TEXT,                           -- null for a get_index_state call by job alone
    request       JSONB NOT NULL CHECK (jsonb_typeof(request) = 'object'),
    exposed       JSONB NOT NULL CHECK (jsonb_typeof(exposed) = 'array'),
    allowed_classifications TEXT[],               -- null for a tool that filters none
    classification_filter_source TEXT CHECK (classification_filter_source IN ('caller', 'default')),
    exists_in_other_tenant BOOLEAN,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX read_audit_source_idx ON read_audit (tenant, source_id, created_at);
CREATE INDEX read_audit_job_idx ON read_audit (tenant, job_id, created_at) WHERE job_id IS NOT NULL;
