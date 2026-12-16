# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The companion file a network needs beside it in the cache, derived rather than admitted.

Derived because the export's own copy is not reproducible: it records a build timestamp and the
absolute path of the machine that produced it, so a document recording its hash would report a
divergence forever and install nothing. Everything the derived document *says*, though, comes from
somewhere named: measured from the export for what the export decided, read from the profile for what
the profile decided, and read from the recipe for the one value only it can decide, the size a pose
profile runs at. None may be a module constant: a value invented here is a value the runtime then obeys.
"""

import re
from pathlib import Path

from acquisition.candidates import CandidateFile, measured_file, required_draft
from acquisition.recipes import AcquisitionRecipe
from media_mcp.pipelines.models import ModelProfile

#: The one name DL Streamer accepts for the sidecar: it derives the path by replacing the network
#: file's own name with this one, so it is a fixed name in the network's directory rather than
#: anything a profile could point elsewhere. The export writes its own copy under the same name,
#: which is why the derived one is written into the build root instead of over it.
METADATA_SIDECAR_NAME = "metadata.yaml"

#: The key the export records its own image size under, as a two-item YAML list.
_EXPORT_IMAGE_SIZE_KEY = "imgsz"


def exported_image_size(produced: Path) -> tuple[int, int]:
    """The `(height, width)` the export itself recorded, read from its own `metadata.yaml`.

    Measured rather than assumed, because `dynamic: true` makes DL Streamer **reshape the network to
    this size**: a wrong value runs inference at the wrong scale and returns plausible detections with
    no error at all. Neither of the two guards can see it — a dynamic network declares no geometry for
    the fingerprint to pin, and the divergence check compares a document promoted from the same wrong
    proposal — so the only honest source is the export's own record. An Ultralytics export always
    writes one; absent or unreadable, that is refused here rather than defaulted, since the default is
    exactly the silent wrong-scale inference this exists to prevent.
    """
    sidecar = produced / METADATA_SIDECAR_NAME
    if not sidecar.is_file():
        raise RuntimeError(
            f"the export left no {METADATA_SIDECAR_NAME} in {produced}, so the image size the "
            "derived sidecar must record cannot be measured"
        )
    dimensions = _image_size_list(sidecar.read_text(encoding="utf-8"))
    if len(dimensions) != 2:
        raise RuntimeError(f"{sidecar} records no two-dimensional {_EXPORT_IMAGE_SIZE_KEY}: {dimensions}")
    height, width = dimensions
    return height, width


def _image_size_list(recorded: str) -> list[int]:
    """The integers of the top-level `imgsz:` list, in the order the export wrote them.

    Parsed with the same narrowness as DL Streamer's own hand-rolled reader rather than with a YAML
    library: only the one key matters, it is written at the top level, and its items are the lines
    beginning with `-` that immediately follow it.
    """
    lines = recorded.splitlines()
    for index, line in enumerate(lines):
        if line.rstrip() == f"{_EXPORT_IMAGE_SIZE_KEY}:":
            return _leading_integer_items(lines[index + 1 :])
    return []


def _leading_integer_items(lines: list[str]) -> list[int]:
    """The integers of a YAML block list, stopping at the first line that is not one of its items."""
    items: list[int] = []
    for line in lines:
        value = line[1:].strip() if line.startswith("-") else ""
        if not value.isdigit():
            break
        items.append(int(value))
    return items


def ultralytics_pretty_name(model_family: str) -> str:
    """The family as Ultralytics spells it in its own metadata: `yolo26s` -> `YOLO26s`.

    The spelling is load-bearing rather than cosmetic. DL Streamer selects the post-processing
    converter by searching the sidecar's `description` for an **uppercase** architecture token —
    `YOLO26`, `YOLO11`, `YOLOv8` — so a lowercase family name selects nothing and the element falls
    back to guessing from `end2end`. Uppercasing only the leading `yolo` reproduces upstream's own
    spelling for every scale and task variant, and it keeps the token that a `yolo11` recipe would
    need just as correct as the one a `yolo26` recipe needs.
    """
    if not model_family.lower().startswith("yolo"):
        raise RuntimeError(
            f"{model_family} is not a YOLO family, so a YOLO sidecar derived for it would name a "
            "model that is not there; declare `derives` only for the network it describes"
        )
    return re.sub("^yolo", "YOLO", model_family, flags=re.IGNORECASE)


def yolo26_detect_metadata(model_family: str, image_size: tuple[int, int]) -> str:
    """The canonical `metadata.yaml` a YOLO26 detection export needs beside its network.

    Its shape is a contract with DL Streamer's own hand-rolled YAML reader
    (`model_api_converters.cpp`), not a formatting choice, and three details are load-bearing:

    - **`description` must contain the architecture token**, which is what selects the `yolo_v26`
      converter; the network's own `rt_info` says only `model_type=YOLO`, which is not a converter
      name, and with no sidecar at all `gvadetect` refuses to preroll with "post-processing is NULL"
      and the pipeline reaches end of stream having detected nothing. It is derived from the profile's
      own family, because a fixed literal would publish a document naming a different model than the
      bytes beside it — the lie in the cache this derivation exists to prevent.
    - **`dynamic` must appear before `imgsz`**, because the reader **discards the line immediately
      following a list**. Measured with `dynamic` in the swallowed position: the network is never
      reshaped and the run dies inside OpenCV with `inv_scale_x > 0`, which reads as a resize defect
      rather than as a parsing one.
    - **the trailing key is a filler that absorbs that loss.** Do not tidy it away; the next line
      after `imgsz` is discarded whatever it says.
    """
    return _yolo26_metadata(model_family, "detect", image_size)


def yolo26_pose_metadata(model_family: str, image_size: tuple[int, int]) -> str:
    """The same document for a YOLO26 pose export, which differs in the two lines that select things.

    `task: pose` is what turns the `yolo_v26` converter into `yolo_v26_pose`, the one that attaches
    17 COCO keypoints to each box: the reader appends `_pose` to the converter name when the task
    contains `pose`. `image_size` is the size the profile runs at, declared by the recipe, because
    the export records the 640x640 it was traced at and a pose profile exists to run at another.
    """
    return _yolo26_metadata(model_family, "pose", image_size)


def _yolo26_metadata(model_family: str, task: str, image_size: tuple[int, int]) -> str:
    height, width = image_size
    return (
        f"description: Ultralytics {ultralytics_pretty_name(model_family)} model\n"
        f"task: {task}\n"
        "end2end: true\n"
        "int8: false\n"
        "dynamic: true\n"
        "imgsz:\n"
        f"- {height}\n"
        f"- {width}\n"
        "names: swallowed-by-the-parser\n"
    )


def derived_files(
    recipe: AcquisitionRecipe,
    committed: ModelProfile | None,
    build_root: Path,
    produced: Path,
) -> tuple[CandidateFile, ...]:
    """Write whatever companion the recipe declares into the build root, and measure it there.

    Written where the export scratch lives rather than into the cache, and measured like any exported
    file, so the admission phase treats a derived byte exactly as it treats a downloaded one: nothing
    is published until it matches a committed document.
    """
    if recipe.derives is None:
        return ()
    destination = build_root / "derived" / recipe.profile_id / METADATA_SIDECAR_NAME
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(_derived_sidecar(recipe, _model_family(recipe, committed), produced), encoding="utf-8")
    return (measured_file("metadata", destination, recipe, committed),)


def _derived_sidecar(recipe: AcquisitionRecipe, model_family: str, produced: Path) -> str:
    """The sidecar the recipe's derivation kind writes, at the size that kind takes its value from."""
    if recipe.derives == "yolo26_pose_metadata":
        if recipe.image_size is None:
            raise RuntimeError(f"{recipe.profile_id}: {recipe.derives} needs a declared image_size")
        return yolo26_pose_metadata(model_family, (recipe.image_size.height, recipe.image_size.width))
    return yolo26_detect_metadata(model_family, exported_image_size(produced))


def _model_family(recipe: AcquisitionRecipe, committed: ModelProfile | None) -> str:
    """Which model the sidecar is describing, from the committed document where there is one.

    The committed document is the authority for a profile that has one; a first proposal has only the
    recipe's draft. Both name the family, and neither is a literal in this module.
    """
    if committed is not None:
        return committed.model_family
    return required_draft(recipe).model_family
