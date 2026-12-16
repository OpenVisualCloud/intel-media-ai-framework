# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""What one network says about itself, and the program that asks it.

Beside the docker machinery rather than inside it: the describe container is the only thing that runs
the program below, but the contract it prints is what `candidates` digests into a fingerprint and what
the unit layer builds by hand. A module named for what it holds is also what keeps the reason the
program travels as text — the image has no pydantic — next to the contract that compensates for it.
"""

from pydantic import Field

from media_mcp.contracts.common import ContractModel

#: The `rt_info` subtree a network built by `acquisition/in_image/` records its derivation under: the
#: source hashes, and what the derivation chose, such as the digits head's gathered columns. The
#: program below spells it as a literal, because it travels as text.
DERIVATION_RT_INFO = "derivation"


#: The program the describe container runs. It travels as a program rather than as an import
#: because the pinned image ships OpenVINO and **no pydantic** (measured), so nothing in the
#: container can import this repository's contracts: the container reports, the host validates.
DESCRIBE_PROGRAM = '''\
"""Print one IR's behaviour-controlling metadata as JSON. Standard library and OpenVINO only."""
import json
import sys


def flattened(value, prefix=""):
    if isinstance(value, dict):
        items = {}
        for key, entry in value.items():
            items.update(flattened(entry, prefix + str(key) + "/"))
        return items
    return {prefix.rstrip("/"): str(value)}


def port(handle, index, direction):
    try:
        name = handle.get_any_name()
    except RuntimeError:
        # Measured: an Ultralytics export leaves its output tensor unnamed, and asking for a name
        # raises rather than returning an empty one.
        name = direction + ":" + str(index)
    return {
        "name": name,
        "partial_shape": str(handle.get_partial_shape()),
        "element_type": handle.get_element_type().get_type_name(),
    }


def subtree(model, key):
    if model.has_rt_info([key]):
        return flattened(model.get_rt_info([key]).value)
    return {}


def describe(path):
    import openvino

    model = openvino.Core().read_model(path)
    described = {
        "model_info": subtree(model, "model_info"),
        "inputs": [port(handle, index, "input") for index, handle in enumerate(model.inputs)],
        "outputs": [port(handle, index, "output") for index, handle in enumerate(model.outputs)],
    }
    derivation = subtree(model, "derivation")
    if derivation:
        described["derivation"] = derivation
    return described


if __name__ == "__main__":
    print(json.dumps(describe(sys.argv[1]), sort_keys=True))
'''


class ModelPortDescription(ContractModel):
    """One input or output tensor as the runtime reports it, including an unnamed one."""

    name: str
    partial_shape: str
    element_type: str


class ModelDescription(ContractModel):
    """What a fingerprint digests: the behaviour-controlling half of a network's own metadata.

    `model_info` is the `rt_info/model_info` subtree, flattened to slash-joined keys, and the only
    other part of `rt_info` that enters is `derivation`, which this repository writes itself and
    which records no path. Leaving out the rest is deliberate rather than an omission: it records the
    conversion that produced the file — `__weights_path`, `conversion_parameters/output_dir`, the
    toolchain version — so digesting it would make the fingerprint move with the build directory
    and destroy the property it exists for.
    """

    model_info: dict[str, str]
    inputs: list[ModelPortDescription]
    outputs: list[ModelPortDescription]
    #: `rt_info/derivation`, flattened, for a network this repository derived from upstream files.
    #: Part of the fingerprint, because it records what the derivation decided: the digits head's
    #: gathered columns are its whole output layer. It names the source files by hash and records no
    #: path, so it does not move with the build directory.
    derivation: dict[str, str] = Field(default_factory=dict)

    def fingerprinted(self) -> dict[str, object]:
        """What the fingerprint digests: every field, leaving `derivation` out where it is empty.

        Left out rather than digested as `{}`, so a network that records no derivation, which is
        every profile committed before this field, keeps the digest its document records.
        """
        exclude = None if self.derivation else {"derivation"}
        return self.model_dump(mode="json", exclude=exclude)
