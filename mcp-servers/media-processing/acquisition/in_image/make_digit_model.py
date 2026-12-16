# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Build the 12-column jersey-digits IR from PaddlePaddle's published PP-OCRv5_mobile_rec ONNX.

Runs only inside the pinned image, with `--network none`, through its own OpenVINO and Python standard
library: no pip install, no download. `acquisition.derived_networks` starts that container after both
inputs were fetched from their allowlisted origin and verified by size and hash.

1. Convert the ONNX with `openvino.convert_model`, the image's own ONNX frontend.
2. Reshape to the static `[1, 3, 48, width]` input (the source is `[?, 3, 48, ?]`).
3. Gather the softmax output to 12 columns: `[blank, '0'..'9', other = 1 - sum(those 11)]`. The columns
   come from `inference.yml`'s `PostProcess.character_dict`, with the alphabet built as PaddleOCR's
   `CTCLabelDecode` builds it, `[blank] + dict + [space]`; the source output width must equal it.
4. Name the output tensor `digit_probabilities`, record provenance in `rt_info/derivation` (the source
   hashes, the gather columns, the alphabet size, the width) and no path, then save FP32 with
   `compress_to_fp16=False` as `<output>/ppocr5_digits.{xml,bin}`. No `model_info` is written: the input
   normalisation is the profile's model-proc, PaddleOCR's `(x - 127.5) / 127.5` on BGR.

Prints one JSON summary, including the largest difference between the gathered columns and the
source's on a fixed random input.

**The OpenVINO calls run in the order they were measured in, and that order is part of the `.xml`.**
Node names are drawn from a per-process counter, so creating one constant earlier moves the names
after it and the `.xml` bytes, though not the weights. The behaviour fingerprint does not see those
names: the ports it digests are `x` and `digit_probabilities`, both named explicitly. The committed
recipe's documentation records the hashes this produces for one image digest. The `builder`
provenance value names this file, which kept its original name.
"""

import argparse
import hashlib
import json
import os
import sys
from typing import cast

# The image's numpy is a system package outside the OpenVINO interpreter's default path.
sys.path.append("/usr/lib/python3/dist-packages")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402  (import follows the path bootstrap above)
import openvino as ov  # noqa: E402  # pylint: disable=import-error  # pyright: ignore[reportMissingImports]  # only the image's OpenVINO interpreter has it
import openvino.opset13 as ops  # noqa: E402  # pylint: disable=import-error  # pyright: ignore[reportMissingImports]  # only the image's OpenVINO interpreter has it
from paddle_dictionary import character_dict  # noqa: E402

NETWORK_NAME = "ppocr5_digits"
INPUT_HEIGHT = 48
#: The output tensor's name, set explicitly. Left unnamed, OpenVINO names the result after its node
#: counter (`Result_9577`), and the behaviour fingerprint, which digests the port names, would move with
#: the counter rather than with the model.
OUTPUT_NAME = "digit_probabilities"
#: The `rt_info` subtree the provenance is written under. `acquisition/descriptions.py` reads the same
#: key into the behaviour fingerprint, so the gather columns and the source hashes are part of it.
DERIVATION_RT_INFO = "derivation"


def _sha256(path: str) -> str:
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def _arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=cast(str, __doc__).split("\n", 1)[0])
    parser.add_argument("onnx", help="the publisher's inference.onnx")
    parser.add_argument("dictionary", help="the publisher's inference.yml")
    parser.add_argument("output", help="the directory the IR is written into")
    parser.add_argument("--width", type=int, default=320, help="the static input width")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    arguments = _arguments(argv)
    onnx_path, yml_path, output, width = (
        arguments.onnx,
        arguments.dictionary,
        arguments.output,
        arguments.width,
    )
    alphabet = ["<blank>"] + character_dict(yml_path) + [" "]
    columns = [0] + [alphabet.index(str(digit)) for digit in range(10)]
    source = ov.convert_model(onnx_path)
    source_input = source.inputs[0]
    source_input_shape = str(source_input.get_partial_shape())
    source.reshape({source_input.get_any_name(): ov.PartialShape([1, 3, INPUT_HEIGHT, width])})
    probabilities = source.get_results()[0].input_value(0)
    if probabilities.get_partial_shape()[-1].get_length() != len(alphabet):
        raise SystemExit(f"the source emits {probabilities.get_partial_shape()} for an alphabet of {len(alphabet)}")
    gathered = ops.gather(
        probabilities,
        ops.constant(np.array(columns, np.int64)),
        ops.constant(np.array(-1, np.int64)),
    )
    total = ops.reduce_sum(gathered, ops.constant(np.array([-1], np.int64)), keep_dims=True)
    other = ops.subtract(ops.constant(np.array(1.0, np.float32)), total)
    probabilities_out = ops.concat([gathered, other], -1).output(0)
    probabilities_out.get_tensor().set_names({OUTPUT_NAME})
    network = ov.Model([probabilities_out], source.get_parameters(), NETWORK_NAME)
    provenance = {
        "source_onnx_sha256": _sha256(onnx_path),
        "source_yml_sha256": _sha256(yml_path),
        "gather_columns": ",".join(map(str, columns)),
        "alphabet_size": str(len(alphabet)),
        "input_width": str(width),
        "builder": "make_digit_model.py",
    }
    for key, value in provenance.items():
        network.set_rt_info(value, [DERIVATION_RT_INFO, key])
    os.makedirs(output, exist_ok=True)
    xml = os.path.join(output, f"{NETWORK_NAME}.xml")
    ov.save_model(network, xml, compress_to_fp16=False)
    output_shape, difference = _gather_check(source, network, width, columns)
    print(
        json.dumps(
            {
                "source_input": source_input_shape,
                "input": source_input.get_any_name(),
                "output_shape": output_shape,
                "alphabet": len(alphabet),
                "gather_columns": columns,
                "max_abs_gathered_minus_original": difference,
                "xml_sha256": _sha256(xml),
                "bin_sha256": _sha256(xml[:-3] + "bin"),
                "ov": ov.__version__,
            }
        )
    )


def _gather_check(source, network, width: int, columns: list[int]) -> tuple[list[int], float]:
    """The derived output's shape and its largest difference from the source's gathered columns.

    Both networks are compiled on the CPU after the IR is saved, so the check cannot change the file.
    """
    core = ov.Core()
    sample = np.random.default_rng(0).uniform(-1, 1, (1, 3, INPUT_HEIGHT, width)).astype(np.float32)
    derived = core.compile_model(network, "CPU")(sample)[0]
    original = core.compile_model(source, "CPU")(sample)[0]
    return list(derived.shape), float(np.abs(derived[..., : len(columns)] - original[..., columns]).max())


if __name__ == "__main__":
    main()
