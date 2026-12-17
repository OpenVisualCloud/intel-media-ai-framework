---
read this when: you are installing the bytes a local model needs, `make prepare-models` proposed something instead of installing it, `make verify-models` refused a cache, you are adding a model profile of your own, or you are swapping a tool's model for one you supply at deployment
owns: how model bytes reach a cache these tools can use — what a committed profile and a recipe each decide, the two commands and their opposite network postures, how a proposal is resolved, what offline verification does and does not prove, and how an operator profile swaps a tool's model without a commit
defers to: docs/using/setup.md for the first-run commands, the mounts, and `MEDIA_MCP_MODEL_CACHE_ROOT`; docs/using/tool-api.md for what `detect_objects` does with an installed profile; docs/using/error-codes.md for the failure a caller sees when a profile is not installed
evidence: the acquisition package implements every phase below, `models/recipes/` holds the committed recipes, `src/media_mcp/pipelines/models.py` is the schema a document must satisfy, `tests/unit/test_model_acquisition.py` covers the phases and the recipes, and `tests/unit/test_model_profile.py` and `tests/unit/test_describe_model.py` cover operator profiles
---
# Model Profiles and Acquisition

**No model bytes are in this repository, its wheel, or its image.** What ships is a *description* of
each model precise enough that bytes acquired later can be proved to be the right ones. This page is
how they get acquired, and what the proof does and does not cover.

Only local models work this way. The hosted models behind `caption_image` and `transcribe_audio` are
an endpoint you configure, with no bytes and no cache — [Try It Locally](setup.md#configuration) has
those variables. And a **detection profile**, which is what everything below is about, is not an
**analysis profile**: the second is an installed package that carries a reducer and an event vocabulary
on top of a model, which [Glossary](glossary.md) separates and
[Try It Locally](setup.md#what-you-configure-decides-which-tools-exist) covers. An analysis profile
*consumes* a detection profile described here, so read this page first if you are writing one and
[Installing an Analysis Profile](analysis-profiles.md) second.

## Three Locations, Three Roles

Their names are similar and their roles are not, so mixing them up is the usual first mistake:

| Location | Holds | Role |
|---|---|---|
| `src/media_mcp/profiles/` | committed profile documents, plus vendored `model-proc` files | **the contract.** Package data, tracked in Git, shipped in the wheel |
| `models/recipes/` | one acquisition recipe per profile | **how to get the bytes.** Read only by `acquisition/`, never at run time |
| the cache, `.models/` by default | the bytes themselves | **untracked and disposable.** Mounted read-only into the server |

Two consequences follow. **The runtime never learns what a profile *is* from the
cache**: the committed document is authoritative and the cache holds only bytes, which is what makes
offline verification meaningful. And **no environment variable names a committed document** — you
point `MEDIA_MCP_MODEL_CACHE_ROOT` at a cache and the documents come from the package, which is why you
cannot install a profile by dropping a file into the cache. The one exception is a fourth location you
own, the operator profile root, described in [Operator Models](#operator-models).

*Installed* therefore means a committed profile whose recorded bytes are present at the recorded size.
Absent bytes are normal, because the catalog is larger than any one machine needs; bytes that disagree
with the document are an operator error, named at startup rather than left to a tool call. **Presence
is not a quality claim**: a profile is a technical selection proved to run in the pinned image, never
an evaluation on labelled media and never a product approval.

## What a Committed Document Freezes

Read `src/media_mcp/pipelines/models.py`. It is the specification rather than a summary of one, it
forbids unknown fields, and a document that does not validate is refused before any media is read.

**A document's threshold is null where its role's element has none**, as for recognition and
re-identification, whose element reads no threshold.

Two of its values explain most refusals:

- **Every file a document names must sit in one directory, and the weights must share the network's
  stem.** The inference element locates the weights and any companion file by filesystem convention
  rather than from anything the server hands it, so a file recorded elsewhere verifies and then cannot
  be found.
- **`pin` says how strongly the bytes are pinned, and a document may not claim more than it has.**
  `content_hash` is a committed URL fetched from an allowlisted origin. The origin is checked at every
  redirect hop and again on the final URL. `upstream_revision` and `toolchain` are produced inside the
  pinned image, so the recorded bytes themselves have no origin to check and what replaces the
  allowlist is this whole procedure. A `toolchain` script may export locally, or fetch prebuilt bytes
  from an unpinned upstream reference; `text-recognition-v1` is the second kind. A `fetch_then_derive`
  recipe (below) records `upstream_revision`: its upstream inputs are fetched like a `content_hash`
  file, by commit, size and hash, but the network the document records is built here from them.

**`inference.precision_hint` pins the precision OpenVINO computes in**, as `f32` or `bf16`. It is not
the IR precision that `precision` records. An FP32 IR runs in bf16 on a CPU that supports bf16 unless
the inference element is told otherwise, and for some networks that changes the result. The hint
reaches the element as `INFERENCE_PRECISION_HINT` in its `ie-config`, after any thread keys. Absent,
the element keeps the plugin's own default. **Only a `text_recognition` profile may record one**,
because `run_frame_ocr` is the only tool whose element applies it so far. A document recording a hint
for any other role is refused at validation, since the detection, event and tracking elements would
ignore it and compile in the default. `text-recognition-digits-v1` records `f32`, because in bf16 that
digits head loses about a sixth of its reads; every other committed profile keeps the default.

**The allowlist is three hosts**, and `acquisition/direct.py` is where it is set:

| Host | Serves |
|---|---|
| `storage.openvinotoolkit.org` | the Open Model Zoo IR behind `text-detection-v1` and `person-reid-v1` |
| `huggingface.co` | the `resolve/<commit>/` URLs behind the derivation inputs of `text-recognition-digits-v1`, and the relative redirect it answers small files with |
| `us.aws.cdn.hf.co` | the CDN that `huggingface.co` redirects large files to |

The CDN host was measured from one network on 2026-10-09. If Hugging Face sends you to another regional
host, preparation stops with `unapproved model redirect` and names the URL. Adding that host is a
supply-chain decision for the repository's owners, not a local fix.

## Two Commands, Opposite Network Postures

```bash
make prepare-models                            # the default bundle
make prepare-models MODELS=ultralytics         # the Ultralytics YOLO models (AGPL-3.0), not in the default bundle
make prepare-models MODELS=coco-detection-v1   # one profile, or a comma-separated selection
make verify-models                             # offline, and covers everything
make check-recipes                             # every recipe's argv, in the pinned image
```

**`prepare-models` is the only step that reaches the network.** A container-exported profile reaches
it only inside the pinned image. A `direct` profile, and the inputs of a `fetch_then_derive` profile,
are fetched by the host process itself, from the allowlisted origins above and nowhere else. `MODELS=`
takes a comma-separated mix of profile identifiers and bundle names from `models/recipes/`; with nothing
set it installs the `default` bundle. An unknown name is refused with the available profiles and
bundles printed.

A `direct` profile skips the phases below. Each file is fetched from its committed URL to a temporary
name, checked against the recorded size and hash, and renamed into place, one file at a time. So a fetch
interrupted between two files leaves some of the profile without the rest, which stops the server at
startup until `prepare-models` is run for that profile again. A container-exported profile runs four
phases, and only the first has a network:

| Phase | Where | What it does |
|---|---|---|
| Export | the pinned image, network on | runs the argv the recipe names, into an ignored build root — never into the cache |
| Describe | a second container, `--network none` | reads the produced network through the image's own OpenVINO and prints its behaviour-controlling metadata |
| Derive | the host | writes the companion file the network needs beside it, where the recipe declares one |
| Admit | the host, no network | compares the candidate with the committed document by size, hash **and** behaviour fingerprint, then publishes the whole profile directory under one atomic rename |

Two pins, because a hash answers the wrong question for an exported model: **a hash says which bytes,
a fingerprint over the network's own metadata says which model.** A re-export can move every byte
without changing anything that matters, and can also hold a plausible size while changing the declared
post-processing, the label order, or the input geometry.

**`verify-models` may never reach the network and cannot be scoped.** `MODELS=` is refused there by
name rather than ignored, because verification is a prerequisite of the container suites: a missing
prerequisite has to stop the host command whether or not you named it. It applies path policy — fully
resolve, require containment in the cache, require a regular file — then compares each recorded size
and hash from an already-open descriptor, and hashes the vendored `model-proc` beside the document. It
reports an uninstalled profile as `not installed` and stops on two absences: an entirely empty cache,
and any profile a recipe declares `required_by` a suite. The behaviour fingerprint is compared at
admission, where a container can read the network, and not here.

[Try It Locally](setup.md#build-the-image-and-prepare-models) owns the first-run flags: which
container user these targets derive rather than ask you for, and which proxy variables they forward.

## What a Recipe Declares

A recipe is a decision about *acquiring* one profile, so it holds nothing the committed document
already owns. `acquisition/recipes.py` is the specification; these are the decisions it asks of you:

- **`profile_id` and `profile_version`**, and the file must be named `<profile_id>.json`. A mismatched
  filename means the catalog keeps reading the old document while your change looks applied.
- **`engine`** — `direct` fetches committed URLs from allowlisted origins, and is the only engine that
  can carry a `content_hash` pin. `dlstreamer_samples` runs one of the pinned image's own download
  scripts, which is why such a profile is pinned by `toolchain` instead. `fetch_then_derive` fetches
  the recipe's `inputs` the way `direct` fetches a file, then runs its `derivation` on them in the
  pinned image with networking disabled.
- **`inputs`** and **`derivation`**, for `fetch_then_derive` only. Each input is a file name, an
  allowlisted HTTPS URL, a size and a SHA-256, all checked before the derivation starts; a refused
  origin or a moved hash stops preparation with nothing derived. The derivation names one of the
  programs committed under `acquisition/in_image/` and its arguments, where `{inputs}/<name>` is a
  declared input and `{output}` the directory it writes the network into. The inputs are removed
  afterwards; only the derived network is measured, compared and proposed.
- **`arguments`**, the argv to run inside the image, and **`produces`**, where under the build
  directory that argv leaves its result. `produces` is a property of the script you named, not a
  preference: the samples wrapper writes `public/<name>/<precision>` while a per-source script
  flattens its export into the directory it is given.
- **`derives`**, the companion file to write beside the network. Declared per recipe because it is a
  property of the network: an IR carrying its post-processing in a vendored `model-proc` needs none,
  and writing a YOLO document beside a model that is not one would be a lie in the cache.
  `yolo26_detect_metadata` records the image size the export recorded. `yolo26_pose_metadata` writes
  `task: pose`, which selects the keypoint converter, at the size the recipe declares.
- **`image_size`**, `height` and `width` in multiples of 32, the size DL Streamer reshapes a dynamic
  network to. Required by `yolo26_pose_metadata` and refused for anything else: a pose profile runs at a
  size its export never recorded, while the detection sidecar measures its own, and two sources for one
  value would be one too many. The committed document pins it through the sidecar's hash.
- **`bundles`**, the names `MODELS=` can select this profile through, and **`required_by`**, the test
  modules that resolve it. Declaring `required_by` is what turns an absent prerequisite into a host
  failure instead of an unresolvable profile deep inside a container run.
- **`draft`**, the values no measurement of the bytes can supply — role, family, precision, `pin`,
  layout, colour order, and the upstream provider, revision, licence and model card. Optionally also
  `preprocessing_backend`, `precision_hint` and `model_proc`, a package-relative file you vendored
  under `src/media_mcp/profiles/model-proc/`; the proposal records that file's hash. Present only
  while the document does not exist yet; once it is committed, the document owns those decisions,
  and a proposal against it keeps the document's model-proc and inference settings.

**An argv is a capability only once it has run in the pinned image.** `make check-recipes` proves
exactly that, and reading a script that appears to support an option is not a substitute.

## When It Proposes Instead of Installing

**`prepare-models` proposes and never overwrites.** For a profile with no committed document, or one
whose export diverges from the committed one, it prints the divergence, writes a proposal under
`<build root>/proposals/` — `.model-build/proposals/` by default — and installs nothing. The proposal
lands outside the package deliberately: a machine-written draft sitting beside reviewed documents is
one somebody mistakes for a reviewed document.

Which case you are in decides the fix:

- **No committed document yet.** Review the proposal as a document rather than as command output, then
  commit it as `src/media_mcp/profiles/<profile_id>.json`. Run `prepare-models` again; this time it
  admits the bytes against what you committed.
- **A divergence under an existing identifier.** For a `toolchain` profile whose script fetches
  prebuilt bytes, a divergence can mean the upstream reference moved rather than a re-export: find out
  which before committing anything. Then commit the next `profile_version`. **Never edit a
  hash, a size or a fingerprint in place** — that is the identifier quietly starting to mean two
  things, and it converts verification into a formality.

A version bump has a second half on any machine that installed the previous version. **Remove that
profile's cache directory too.** A recorded path carries no version and publication replaces a whole
profile directory rather than adding to it, so a bumped document and an old cache disagree by
construction. Both commands name the directory and the command to run rather than leaving you to work
it out.

## The Limit of the Proof

**A first acquisition of an exported profile is trust on first use, and a revision pin does not remove
that.** The bytes a `toolchain`- or `upstream_revision`-pinned profile hashes are produced locally, or
fetched by the image's script from an unpinned reference, and nothing about them is hash-pinned
upstream, so no upstream statement corroborates them. That holds for a `fetch_then_derive` profile
too: its inputs are hash-pinned, but the network it records is built locally from them, so a first
derivation is still trust on first use, even though the same image digest rebuilds it byte for byte.
Only
the acquisitions after the first verify against a human-reviewed document. A `content_hash` profile is
the exception and the strongest form, which is why it is kept wherever a model is published as
ready-made IR at a stable URL.

Nothing here is a licence clearance either. **No weights are redistributed from this repository**:
`THIRD-PARTY-PROGRAMS` records each profile's origin, revision and terms, and those terms describe
what an operator acquires rather than what anybody grants you.

## Adding a Profile of Your Own

Onboarding normally writes **no acquisition code**. Read an existing recipe and the model that
validates it, then:

1. Commit a recipe under `models/recipes/`, including its `draft`.
2. `make prepare-models MODELS=<profile-id>`. It exports, fingerprints, derives, and proposes.
3. Review the proposal, then commit it as the document under `src/media_mcp/profiles/`.
4. `make prepare-models MODELS=<profile-id>` again, which now admits and installs.
5. `make verify-models` offline, then `make check-recipes` to prove the argv in the image.

Sizes, hashes, the behaviour fingerprint, the label list and the measured input shape are
*observations*: they exist only after a real acquisition and arrive from the proposal in step 3. The
identity, role, provenance, licence, `pin`, layout and colour order are *decisions*, and they are
yours to write in step 1. **Never invent a placeholder for an observation, and never adjust one to make
verification pass.**

## Operator Models

**An operator profile swaps a tool's model at deployment, with no commit and no image rebuild.** You
put the model's bytes in the model cache, `make describe-model` measures them and writes a profile
document into a directory you own, and the server installs it on its next start beside the committed
profiles. Callers then select it by its identifier and version, exactly as they select a committed one.

```bash
# 1. the bytes, in one cache directory: exactly one .xml, its same-stem .bin, and metadata.yaml if the export has one
cp -r my-detector/ .models/my-detector/
# 2. the document, written into the operator profile root
make describe-model MODEL_DIRECTORY=my-detector MODEL_NAME=my-detector MODEL_ROLE=object_detection \
     OPERATOR_PROFILE_ROOT=/srv/operator-profiles DESCRIBE_OPTIONS="--license Apache-2.0 --threshold 0.4"
# 3. restart the server with MEDIA_MCP_OPERATOR_PROFILE_ROOT=/srv/operator-profiles
```

The command prints the identifier, such as `operator.my-detector-3c6f0e9a1d2b7c45`, and the restart line.
Running it again on the same bytes and decisions changes nothing; it refuses to overwrite a different
document at the same path.

| Tool | How a deployment swaps its model |
|---|---|
| `detect_objects` | an operator profile with role `object_detection` |
| `run_frame_ocr` | an operator profile with role `text_recognition`, recorded with its model-proc (`--model-proc`), which carries the alphabet |
| `track_objects` | an operator profile for `pose_estimation` and one for `person_reidentification`; a caller names both, and either may be committed |
| `detect_video_events`, through `examples/cooccurrence` | `MEDIA_MCP_EXAMPLE_DETECTION_PROFILE=<id>@<version>` names any installed detection profile, an operator's included. The analysis identifier becomes `example-cooccurrence+<id>@<version>`, because an event's lineage names no model; the default `coco-detection-v1@1` keeps `example-cooccurrence` |
| `caption_image`, and `transcribe_audio` on the endpoint | `MEDIA_MCP_INFERENCE_VISION_MODEL` and `MEDIA_MCP_INFERENCE_TRANSCRIBE_MODEL` select the default hosted model, and `_VISION_PROFILES` and `_TRANSCRIBE_PROFILES` list the ones a caller may choose instead ([Setup](setup.md)); nothing local is involved |

Each tool takes only models it can read, and checks that on every call, for an operator profile exactly
as for a committed one. `run_frame_ocr` needs a static input and a PaddleOCR-style CTC alphabet in the
model-proc, and refuses any other before it opens the source. `track_objects` needs 17 COCO keypoints from
the pose model and a 256-value vector from the re-ID one; it can only see a model's output once it
runs, so another shape is refused during the call, as `MODEL_PROFILE_UNAVAILABLE`, rather than at
startup. [Tool API Reference](tool-api.md) and
[Failure Code Registry](error-codes.md) name what each refuses. A deployment's re-ID weights override
replaces only the profile its parent identifier and version name, so it never applies to an operator
re-ID profile unless it was admitted for that one. An operator document of any other shape, a speech
model's included, is refused at startup.

**The identifier is derived from the document's content.** It is `operator.<name>-<digest>`, where
`<digest>` is the first sixteen hex digits of SHA-256 over the document's canonical JSON, with sorted
keys, no whitespace, and `profile_id` removed. The document records every file's size and SHA-256 and the
model-proc's, so the identifier is pinned to the bytes by a 64-bit content digest: short enough to type,
and any accidental or casual change to the document changes it. Edit anything, a threshold
included, and the server refuses the document at startup, naming the identifier its content now digests
to; rerunning `make describe-model` writes the successor under that new identifier, and callers move to
it deliberately. Committed identifiers never start with `operator.`.

What `make describe-model` records:

- **Measured:** each file's size and SHA-256 on the host; the behaviour fingerprint, label list and
  input shape, read through the pinned image's OpenVINO with `--network none`, exactly as admission
  reads them.
- **Decided by you:** `--layout` (`NCHW` by default), `--color-order` (`BGR`), `--threshold` (`0.5`
  for a detector), `--model-family` (the name), and `--provider`, `--revision`, `--license`,
  `--license-url`, `--model-card-url` and `--precision`, each recorded as `not stated by the operator`
  unless you say. `--model-proc FILE` records a DL Streamer model-proc, stored under
  `<root>/model-proc/<sha256>.json`.
- **Refused:** a directory outside the cache; an output root that equals, contains or sits inside the
  cache or the package's profile directory, which the server would refuse; a threshold that is not a
  finite number from 0 to 1; weights whose stem differs from the network's; an Ultralytics network,
  which declares `model_type=YOLO`, without its `metadata.yaml`, since the element then reports no
  detections rather than an error; and a detector with neither labels nor a model-proc.

**What the server checks.** `MEDIA_MCP_OPERATOR_PROFILE_ROOT` needs `MEDIA_MCP_MODEL_CACHE_ROOT`, and
may not equal, contain or sit inside the cache, the workspace, or the package's profile directory, and
the server must be able to list it. At startup each `<root>/<id>.json` must validate as an image model
profile, record `pin: "operator_supplied"`, carry the identifier its content digests to under that file
name, name the runtime the committed profiles are pinned to, pass the same refusals `make describe-model`
applies, and have every recorded file present at its recorded size. A `metadata.yaml` beside the network
that the document does not record is refused for any model type, because the element reads it by name.
A document written before the image was re-pinned is refused too; rerunning `make describe-model` writes
it under a new identifier. A failure stops startup, naming the variable, the
document and each path. Unlike a committed profile, **absent bytes are an error**, because you wrote the
document to serve it. The document is read once, at startup: editing it while the server runs changes
nothing until the next start. `detect_objects` then sizes and hashes the bytes and the model-proc on
every call, as for a committed profile. `examples/cooccurrence` verifies its detector once, at startup,
and runs the stored paths after that. The startup line marks each one:

```text
media-mcp: model profiles installed: coco-detection-v1@1 (object_detection), operator.my-detector-3c6f0e9a1d2b7c45@1 (object_detection, operator-supplied, not reviewed by this repository)
```

**Nothing upstream corroborates an operator profile.** Its hashes are taken from your bytes, so it is
trust on first use, and nobody in this repository reviewed it, which is what `operator_supplied` says.
`make verify-models` covers committed profiles only; the per-call size and hash is an operator profile's
check. Licence terms are yours to record and to honour. In a container, mount the root read-only and set
the variable to its path inside the container: `make serve-http` mounts no operator root.
