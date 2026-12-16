# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Acquire, fingerprint, admit, and propose the model profiles in `models/recipes/`.

Beside `publication/` rather than inside it, and outside `src/` on purpose. `publication/` publishes
this repository's tool surface outward; this package brings model bytes *in*. Neither ships: the
wheel packages only `src/media_mcp`, and the `Dockerfile` copies neither, so nothing here can be
imported by the runtime — which is what keeps the committed profile documents the only thing the
runtime learns a profile from.

Four phases, three of them offline:

1. **Export** — `containers` runs the pinned image with networking on, `MODELS_PATH` and `HOME`
   bound into an ignored build root. Never inside the model cache: those scripts build and tear down
   multi-gigabyte virtual environments under `$HOME`, while the cache is mounted read-only into
   every integration run, is walked by `--verify-only`, and has an explicit published-mode policy.
2. **Fingerprint and derive** — a second container with `--network none` reads the produced network
   through the image's own OpenVINO and prints its behaviour-controlling metadata. That program and
   the contract its output is validated against are `descriptions`, beside the docker machinery
   rather than inside it, because the fingerprint is what the host does with them; `candidates`
   validates and digests the result. Where a recipe says so, `derivations` also derives the
   companion file the network needs beside it in the cache. Derived rather than copied from the
   export: the export's own companion records a build timestamp and the absolute path of the machine
   that produced it, so its hash would move on every run and a divergence would be reported forever.
3. **Admit** — on the host, with no network. `preparation` compares the candidate with the committed
   document's files *and* fingerprint, then publishes through the existing `ExternalAssetImporter`,
   which verifies with its descriptors held, stages, publishes under one atomic rename, and sets the
   published modes. Because publication is all-or-nothing, a re-import replaces the whole profile
   directory rather than adding to it — and a cache holding another version's bytes under this
   version's paths therefore cannot be reconciled at all. `installation` owns that refusal for both
   this phase and the offline mode, because the directory to remove is the only thing that ends the
   propose-bump-prepare loop.
4. **Propose, never overwrite** — for a profile with no committed document, or one whose export
   diverges from the committed one, `candidates` writes a proposal into the build root, prints the
   divergence, and publishes nothing and installs nothing. There is no fallback tier: the runtime
   must never verify against digests derived from bytes that just arrived. A divergence under an
   unchanged identifier is resolved by committing the next `profile_version`, never by editing hashes
   in place.

The committed document is the authority throughout. This package reads it, compares against it, and
proposes a successor; it never writes one that the runtime would load.

`scripts/prepare_models.py` is the command-line front for all of it, and `verification` is the
separate offline mode that never acquires anything.
"""
