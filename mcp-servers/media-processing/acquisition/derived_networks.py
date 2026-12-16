# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The `fetch_then_derive` engine: fetch hash-pinned inputs, then build the network from them offline.

For a model whose publisher ships something other than the IR a profile needs — PaddlePaddle's
PP-OCRv5 recogniser is an ONNX graph with an 18,385-class head, and the digits profile needs 12
columns — but ships it at a stable, commit-pinned URL. Two steps, in this order:

1. **Fetch** each declared input through `direct.download_verified`, so the inputs get exactly the
   `direct` engine's origin policy: an allowlisted host on the request, at every redirect hop and on
   the final URL, then size and hash verified. Into a scratch directory under the build root, which
   is removed afterwards whatever happens.
2. **Derive** in the pinned image with `--network none`, running one of this repository's own
   programs from `acquisition/in_image/` on the verified inputs, both mounted read-only. The output
   lands under the build root, where `preparation` measures, fingerprints, compares and proposes it
   exactly as it does an export.

So the inputs carry a content pin and the network does not: its bytes are produced here, by the image's
own OpenVINO. They are reproducible for one image digest (three measured builds were identical), but no
upstream statement corroborates them, so a first acquisition is still trust-on-first-use and a human
commits the hashes. That is why such a profile records `pin: upstream_revision` rather than
`content_hash`.
"""

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from acquisition.catalog import pinned_compatibility
from acquisition.containers import run_in_named_container
from acquisition.direct import download_verified
from acquisition.identity import container_identity
from acquisition.recipes import INPUTS_TOKEN, OUTPUT_TOKEN, AcquisitionRecipe

#: The committed programs a derivation may run. Mounted read-only, never installed into the image.
DERIVATION_PROGRAMS = Path(__file__).resolve().parent / "in_image"

CONTAINER_PROGRAMS = "/derivation"
CONTAINER_INPUTS = "/inputs"
CONTAINER_OUTPUT = "/derived"

#: Named for the reason `containers` names its own: `--rm` does not survive a killed client.
DERIVE_CONTAINER_PREFIX = "media-mcp-derive"
#: A conversion and two CPU compilations of one small network. Measured builds took well under a minute.
DERIVE_TIMEOUT_SECONDS = 900


def derive_container_name(recipe: AcquisitionRecipe) -> str:
    return f"{DERIVE_CONTAINER_PREFIX}-{recipe.profile_id}"


def docker_derive_command(
    recipe: AcquisitionRecipe, inputs: Path, output: Path, image: str, *, identity: str
) -> list[str]:
    """The derivation container: no network, the program and the inputs read-only, one writable output."""
    if recipe.derivation is None:
        raise RuntimeError(f"{recipe.profile_id}: a fetch_then_derive recipe declares a derivation")
    return [
        "docker",
        "run",
        "--rm",
        "--network",
        "none",
        "--name",
        derive_container_name(recipe),
        "--user",
        identity,
        # The program directory is read-only, so Python must not try to cache bytecode beside it.
        "--env",
        "PYTHONDONTWRITEBYTECODE=1",
        "--volume",
        f"{DERIVATION_PROGRAMS}:{CONTAINER_PROGRAMS}:ro",
        "--volume",
        f"{inputs}:{CONTAINER_INPUTS}:ro",
        "--volume",
        f"{output}:{CONTAINER_OUTPUT}",
        image,
        "python3",
        f"{CONTAINER_PROGRAMS}/{recipe.derivation.script}",
        *(_container_argument(argument) for argument in recipe.derivation.arguments),
    ]


def _container_argument(argument: str) -> str:
    if argument == OUTPUT_TOKEN:
        return CONTAINER_OUTPUT
    if argument.startswith(f"{INPUTS_TOKEN}/"):
        return CONTAINER_INPUTS + argument.removeprefix(INPUTS_TOKEN)
    return argument


def derive_candidate(recipe: AcquisitionRecipe, build_root: Path) -> Path:
    """Fetch and verify every input, derive the network from them, and return where it was written.

    The output directory is emptied first, so `candidate_files`' "exactly one `.xml`" reads this
    derivation and never a leftover of an earlier one.
    """
    output = build_root / "derived-networks" / recipe.profile_id
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    with TemporaryDirectory(prefix=f".{recipe.profile_id}.", suffix=".inputs", dir=build_root.resolve()) as staging:
        inputs = Path(staging)
        for spec in recipe.inputs:
            download_verified(
                inputs,
                {
                    "url": spec.url,
                    "path": spec.name,
                    "size_bytes": spec.size_bytes,
                    "sha256": spec.sha256,
                },
            )
        _run_derivation(recipe, inputs, output)
    return output


def _run_derivation(recipe: AcquisitionRecipe, inputs: Path, output: Path) -> None:
    command = docker_derive_command(recipe, inputs, output, pinned_compatibility().image, identity=container_identity())
    print(f"deriving {recipe.profile_id}: {' '.join(command)}")
    completed = run_in_named_container(
        command,
        name=derive_container_name(recipe),
        timeout=DERIVE_TIMEOUT_SECONDS,
        capture_output=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"{recipe.profile_id}: the derivation failed with {completed.returncode}: "
            f"{completed.stderr.strip()[-2000:]}"
        )
    print(completed.stdout.strip())
