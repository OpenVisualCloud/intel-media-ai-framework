# Published Contracts: media-mcp

Generated, checked-in JSON Schema documents so a caller can read what the media-processing server's
tools return without running Python. **Do not edit a `*.schema.json` file by hand** — every document
here is generated from `mcp-servers/media-processing/publication/registry.py` by `make export-schemas`
in that directory, and its `tests/contract/test_published_schemas.py` fails when a document and its
models disagree. Paths named below without a leading `mcp-servers/` are relative to that server.

**Why the documents sit here and the code that writes them sits there.** A published contract is an
interface the repository offers, and it is read by components that never import the server — so it
lives where a reader looks for an interface. Ownership does not move with it: the media-processing
server owns every document in this directory, and nothing else writes to it.

## One Family, Ours

This directory holds the contract families that server owns and defines: identity, time, artifact,
evidence, provenance, and error. Each document is identified as `urn:imf:media-mcp:<family>:<version>`,
and the version is a bare integer.

Nothing here is authored on another team's behalf: this repository produces media tools and authors no
other team's contracts, so these documents describe our own output.

## How to Read One

1. Read the document. `x-media-mcp-contract.entry_points` names the top-level shapes; `operations`,
   where present, maps each operation to its request and response.
2. Read the examples under `examples/<family>/`. The `valid/` cases are what we produce or accept; the
   `invalid/` cases are what we reject. Both are executable fixtures — they cannot drift from the
   models.
3. If you implement against a document and our validation rejects you anyway, that is a defect on our
   side. Tell us, and the check that would have caught it lands with the fix.

Fields are meant to be defensible rather than convenient: integer-nanosecond time, half-open ranges,
evidence kept separate from lineage, checksum-bearing artifact references, and strict schemas that
reject an unknown field instead of silently ignoring it.

**How far a document is guaranteed to match what we enforce.** Every example is validated against the
published document *and* against the model, so the two agree on every payload shipped here. Two rules
are known to live only in the model and are named in the test with their reasons: a range whose end
must exceed its start, which is a cross-field comparison JSON Schema cannot express, and inline media
inside free text, which is a content check.

**Two broader agreement checks are owed with the first status-bearing response.** They probe
model-versus-document verdicts payload by payload, and they need a request/response envelope to probe;
the families here carry only the cross-field rules above. **A rule with no probe is unverified in both
directions**, so they land with the first contract that publishes a status-bearing response.

## Versioning

A version is bumped when a published shape changes in a way a consumer could notice, and that rule is
enforced rather than only stated. `published-shape-seals.json`, beside these documents, records one
digest per `$id`, taken over the constraint set of the document published under it — the `$defs` subtree
with annotations stripped, so the digest moves exactly when the set of payloads the document accepts
moves, and a prose edit alone never demands a bump.
`tests/contract/test_published_schemas.py::test_a_published_shape_never_changes_under_an_unchanged_version`
fails when a sealed `$id`'s shape changes and names the bump as the remedy. That is a different check
from the drift test above, which regenerates each document from the models and so *enforces* a
tightened model instead of noticing it.

A bump stays one edit: change the version in `publication/registry.py` and run `make export-schemas`.
The new document arrives under a new `$id` and is sealed on the next test run, while the superseded
document and its seal are both dropped. The seal file is generated bookkeeping — commit it with the
regenerated documents, and never hand-edit a digest to make the check pass.

Both directions of change cost a version. A tightened constraint — closing an open string to a set of
values, say — means the same payload can validate under one version and not the other. An **added
field** costs one too: a holder of the older document rejects a payload carrying the new field rather
than ignoring it, because these documents forbid unknown properties. That is why an addition costs a
version here when elsewhere it would be compatible.
