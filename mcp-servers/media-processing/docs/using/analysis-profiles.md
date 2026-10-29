---
read this when: the detect_video_events tool is missing from your server's tool list, or you are writing the analysis profile that makes it appear
owns: what an analysis profile package is, the port it must satisfy, how a reducer is expected to behave, and how a composition root installs one
defers to: docs/using/setup.md for the server's own configuration and mounts, docs/using/model-profiles.md for how model bytes reach a cache, docs/using/tool-api.md for what a caller sends and receives, docs/using/error-codes.md for the failures a caller sees
evidence: examples/cooccurrence/ is a working profile package, src/media_mcp/pipelines/events.py is the port it satisfies, and tests/unit/test_example_cooccurrence.py proves its rules
---
# Installing an Analysis Profile

**`detect_video_events` is absent from a default server, and no configuration switch turns it on.** It
appears when somebody supplies an *analysis profile*, and nothing here supplies one, because a profile is
code — a model plus the decision that turns detections into events — and production code never imports
it. So the tool is not disabled; there is simply nothing yet for it to run.

This page is what to write. [`examples/cooccurrence/`](../../examples/cooccurrence) is a complete working
package doing exactly what this page describes, and it is the thing to copy. Run it before you read
further:

```bash
make image                                                 # once; needs network
make prepare-models                                        # once; needs network
make serve-example-http WORKSPACE=/path/to/workspace        # http://127.0.0.1:8767/mcp
```

The first two are one-time and are the same two the README's quick start runs; `serve-example-http`
deliberately does not depend on them, because an operator restarts a server far more often than either
changes. Skip `make image` and Docker reports `pull access denied` for a registry that has nothing to do
with you.

That serves the deterministic media tools plus `detect_video_events`, backed by the committed
`coco-detection-v1` detector, reporting an event where a person and a bicycle appear in the same
analysed frame — at most one every two seconds, and only for detections the model reports above its own
0.5 threshold. `LABELS=person,car` changes the pair. Run as `python -m examples.cooccurrence`, the
package also reads `MEDIA_MCP_EXAMPLE_DETECTION_PROFILE=<id>@<version>` to run over another installed
detector, an [operator profile](model-profiles.md#operator-models) included, and then reports under
`example-cooccurrence+<id>@<version>`, because an event's lineage names no model.
`make serve-example-http` passes neither that variable nor an operator root, so it always runs the
default.

**Nothing internal is involved, and that is not a licence clearance.** The example deliberately uses no
admitted internal asset, so it runs from a fresh clone. The detector behind it is still a third-party
model whose declared terms are AGPL-3.0 and whose training-data rights, redistribution, and external-use
approval are **unresolved** — running it locally for mechanics is not a rights review, and neither is
this page. Read [`THIRD-PARTY-PROGRAMS`](../../THIRD-PARTY-PROGRAMS) before any product use, and
[Model Profiles and Acquisition](model-profiles.md) for why a profile existing here is a technical
selection rather than an approval.

## The Three Pieces, and Why They Are Separate

| Piece | Owns | In the example |
|---|---|---|
| A reducer | the decision: observed frames in, events out. No model, no I/O | [`reducer.py`](../../examples/cooccurrence/reducer.py) |
| A profile | binding a verified model to that decision, satisfying the port | [`profile.py`](../../examples/cooccurrence/profile.py) |
| A composition root | assembling and serving a server with the profile installed | [`__main__.py`](../../examples/cooccurrence/__main__.py) |

The split is not ceremony. The reducer is where all the value and all the subtlety live, and keeping it
free of models and files is what lets you prove it against synthetic frames in milliseconds instead of
against video in minutes. The profile is a dozen lines of mapping. The root exists only because the
dependency direction runs one way — your package imports `media_mcp`, never the reverse.

## The Port Your Profile Must Satisfy

[`src/media_mcp/pipelines/events.py`](../../src/media_mcp/pipelines/events.py) is the authority and is
worth reading in full — it is short, and every field carries the reasoning this page summarises.
`AnalysisProfile` is a `Protocol`, so there is
nothing to subclass and no registry to enter — any object carrying these attributes and a `reduce`
method is a profile:

| Field | What it decides |
|---|---|
| `profile_id`, `profile_version` | how a caller selects you. The **pair** is your identity, and re-cutting a profile means a new version rather than new bytes under the old one |
| `reducer_id` | which decision produced an event, reported as lineage so a stored result can be re-derived when you change it |
| `event_taxonomy`, `event_taxonomy_version` | the vocabulary your `event_type` values belong to |
| `analysis_fps` | the rate frames are sampled at. Presence needs very little; motion needs a lot, and costs linearly |
| `analysis_width`, `analysis_height` | the geometry every frame is scaled to before inference. **Yours, not the source's** — pick an aspect ratio your sources share or accept distortion |
| `threshold` | the detector's own floor, passed to the inference element |
| `labels` | the detection labels your reducer reasons about. See below; this one is dangerous |
| `network_path` | the verified model to load |
| `model_proc_path` | the post-processing description, or `None` where the network carries its own |
| `thumbnails_required` | whether each event gets a published JPEG of its frame |
| `reduce(frames)` | the decision |

### `labels` Is the Field That Bites

Every observation whose label is not in your `labels` tuple is discarded before your reducer sees it. A
profile that declares the wrong vocabulary therefore analyses the whole range, runs the model on every
frame, throws all of it away, and reports **an empty event list with `status: "ok"`** — which is
indistinguishable from a video in which nothing happened. There is no error and nothing in the reply
hints at it.

Two rules keep you out of that:

- **Spell each label the way the runtime spells it.** DL Streamer splits a network's embedded label
  string on spaces, so a COCO detector emits `sports_ball`, `traffic_light` and `cell_phone` — not the
  canonical COCO spellings. A model profile's `fingerprint.labels` records the runtime's own spelling in
  the runtime's own order, and is the list to copy from.
- **Check your labels against the model at startup, not at call time.** The example refuses to build at
  all when its rule names a class the detector never emits, and says so with the model's own list. That
  turns an unexplainable empty result into a server that will not start with a message naming the typo.

### `model_proc_path` Is Usually `None`

A network exported with its post-processing embedded in its own metadata needs no separate description,
and passing one anyway can *suppress* that metadata and yield an empty or confidently wrong result
rather than an error — so more configuration is sometimes the defect. A network with a *dynamic* input
shape is also refused outright by the inference element once a model-proc declares a resize, and locally
exported detectors are usually dynamic. When in doubt, pass nothing and check you get detections.

## What a Reducer Is Expected to Do

The frames reaching `reduce` are already filtered to your labels and already in **pixel centre-form in
the analysed frame's own coordinate space** — the runtime converts from the corner-and-extent form the
detector reports, so no reducer repeats it. Beyond that:

- **Integer nanoseconds, always.** Compare `source_pts_ns` values directly. Deriving float seconds from
  a nanosecond timestamp to compare durations is how a boundary case comes to depend on a rounding.
- **Debounce.** A situation that persists across thirty frames is one event, not thirty, and nothing
  upstream will collapse them for you.
- **Decide whether you look forward.** A reducer that only reads the frame in hand and its own past
  could later be adapted to live input; one that scans ahead — to reject an event on what happens next —
  is a batch decision over the whole sequence and never can be. The example is the first kind
  deliberately, so both shapes are visible.
- **Report a detection confidence, in `[0, 1]`, and say so.** What you can honestly return is how well
  evidenced the observation was. It is not the probability that the thing you named actually happened,
  and a field that could be read the other way is one somebody will read the other way. **The bound is
  yours to hold**: the reducer's own `DetectedEvent` does not enforce it, the public `VideoEvent` does,
  and the gap between them is not a safe place to be — a value above 1 currently fails validation
  *after* the service has published a thumbnail for every event, so the call fails without a registered
  failure code and leaves those artifacts behind. Normalise before you return.
- **At most 256 events per reply.** A range holding more is refused with `UNSUPPORTED_MEDIA` rather than
  answered with a shortened list a caller could not distinguish from a complete one, so a dense profile
  wants a coarser event or a caller that asks over shorter ranges.

## The Composition Root

Yours will be nearly identical to
[the example's](../../examples/cooccurrence/__main__.py). Read the production entry point's
configuration in [Try It Locally](setup.md), then reuse `provision_context`, `build_server`,
`report_ready` and `serve` rather than restating any of them:

```python
configuration = ServerConfiguration.from_environment(os.environ)
profile = YourProfile.from_cache(Path(cache_root), ...)      # verifies before serving
event_analysis = EventAnalysisDependencies(
    profiles={(profile.profile_id, profile.profile_version): profile},
    analyzer=GstVideoEventAnalyzer(),
)
context = provision_context(configuration)
server = build_server(configuration, event_analysis, execution_context=context)
```

Four things are easy to get wrong, and each has been wrong here at least once:

- **Honour the configured transport.** Reading `MEDIA_MCP_TRANSPORT`, validating it, and then running
  stdio unconditionally means selecting `http` exits 0, binds nothing, and warns nobody.
- **Verify the model before the server exists**, so absent or altered bytes stop startup instead of
  failing a call much later with nothing to point at.
- **Announce what you installed, on stderr.** The server's own reporting walks the model cache and
  cannot see an injected analysis profile, so without a line of your own an operator's log says nothing
  about the one tool your root exists to add. stdout carries the JSON-RPC stream; never print there.
- **Pass no label list to the analyzer.** It reads the vocabulary from the profile. An analyzer-side
  default is correct for exactly one profile and silently wrong for every other.

## Running It

Your package is not in the image — profile packages are deliberately excluded — so it is bind-mounted
read-only at run time and launched instead of the production entry point. `make serve-example-http` does
this for the example; read its recipe in the `Makefile` for the exact `docker run`, and note the two
lines that make a bind-mounted package importable: `WORKDIR /app` plus `python -m` putting the working
directory on the path.

Then call `server/discover`, or read `tools/list`, and confirm `detect_video_events` is there. What a
caller sends it, and what comes back, is [Tool API](tool-api.md#detect_video_events).

| You want | Read |
|---|---|
| how model bytes reach a verifiable cache | [Model Profiles and Acquisition](model-profiles.md) |
| the server's own variables and mounts | [Try It Locally](setup.md) |
| what a caller sends and receives | [Tool API](tool-api.md#detect_video_events) |
| what a failure means | [Failure Code Registry](error-codes.md) |
| what a word here means | [Glossary](glossary.md) |
