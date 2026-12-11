# Security & Limitations

[api reference](api-reference.md) · [architecture](architecture.md) · [configuration](configuration.md)

- No authentication/authorization on the MCP/REST endpoints themselves —
  the compose file publishes the port on `127.0.0.1` only, and it is meant to
  be reached through an authenticating gateway (a LiteLLM gateway, for
  example) that provides authentication and authorization.
- **Classification is a fail-closed filter, not authorization.** Every asset
  is indexed with one of `public`, `internal`, `confidential` or `restricted`,
  and the database keeps each moment's copy equal to its asset's. Indexing
  never changes a stored classification. `search` and `retrieve_evidence`
  return only the classifications in `allowed_classifications`, and a call
  that omits it gets `DEFAULT_ALLOWED_CLASSIFICATIONS` (`public,internal`), so
  `confidential` and `restricted` content needs an explicit request. That list
  is still a caller-supplied argument: this server does not know who the caller
  is or what they are cleared for. Authentication and authorization are the
  the gateway's, in front of this server.
- `tenant` is part of every key and every query, and the database refuses a
  row that references another tenant's records, so tenants' data cannot mix.
  It is still a caller-supplied argument, not an authenticated identity: the
  boundary is only as strong as whatever decides which tenant a caller names.
- `delete_content` permanently removes index rows for whichever tenant the
  caller names, with no undo and no check that the content is still referenced
  elsewhere. Blocking a deletion while production bundles depend on the content
  is a control-plane concern, not something this server can see. Every call
  writes a `deletion_record` in the same transaction, so a deletion that cannot
  be audited does not happen; media bytes are never deleted here.
- `clear_index` removes a whole tenant's index the same way. Requiring the tenant
  twice, with no default, guards against a mistyped or defaulted argument, not
  against a caller that means it: who may clear a tenant is the gateway's to decide.
  `select_embedding_model` changes only an empty tenant, so it cannot make indexed
  content unsearchable.
- Every read is recorded: `search` in `search_trace`, `retrieve_evidence`,
  `get_index_state` and `create_text_embedding` in `read_audit`, each with the
  caller's `job_id`; an embedding call's row keeps a digest of the text, never the
  text. Every `reindex` call leaves a `reindex_call` row with its own `job_id`. A read
  whose record cannot be written fails instead of returning its result. A read
  that found nothing records whether the content exists under another tenant,
  and so does a `search` narrowed to a `content_id` that returned nothing; the
  caller only ever sees not-found or an empty list. Traces keep the query text.
  An operator purges traces older than `SEARCH_TRACE_RETENTION_DAYS` with
  `python -m search.purge_traces`; nothing schedules it, and while no period is
  set (the default) the purge refuses and nothing is deleted. Read audits, indexing and deletion records are never purged.
- Each returned moment's `access_policy` names the tenant, the classification
  and whether the caller's list or the default admitted it. It describes the
  filter this server applied, not a check that the caller may see the moment.
- Artifact bytes (frames/crops/clips/thumbnails) are never stored or served
  by this service, only references: `artifact_id`, `kind` and `uri` per entry
  in a resolved moment's `artifacts`, the moment-level `frame_uri` and
  `source_uri`, and a detection's `crop_uri`. A `uri` is an address to quote or to
  hand to whatever serves that storage; nothing here dereferences it.
- The stored reference keeps everything the producing tool sent, including
  the artifact's own `sha256`, but that digest is deliberately not published.
  It is a sha256 of bytes standing beside `content_id`, which is also a
  sha256 of bytes, and the two are not interchangeable: an artifact digest
  passed where a `content_id` belongs is well-formed, matches nothing, and
  returns an empty result with no error. Withholding it removes the only
  place a caller could pick up the wrong one.
- Reference-only access is unconditional: it holds for every moment whatever
  its `classification`, so no result carries a byte-access status field for
  the caller to read before acting on the reference it already has.
- The keyword/sparse retrieval leg (`fts`) uses Postgres's `'english'`
  text-search configuration and is English-only by construction. Non-English
  speech and captions are retrievable through the dense (embedding) leg only,
  at reduced recall on that leg alone since RRF loses one of its two signals.
- A search's `from_ns`/`to_ns` filter keeps a moment whose time span overlaps
  the window. A sampled frame's span is close to an instant unless the
  `source` block of its bundle carried the asset's `duration_ns`, so the filter
  is only as precise as the coverage the indexing caller supplied.
