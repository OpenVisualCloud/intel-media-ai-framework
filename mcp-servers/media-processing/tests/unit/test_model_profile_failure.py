# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""How a model-profile failure becomes a typed result.

**This file exists because a defect got past review.** `OperationFailure.inference_stage` reads `.code`
and `.retryable` off the error it is handed, and `ModelProfileError` declared only `.code`. Every
service that routed a profile failure through that translator raised `AttributeError` instead of
returning a result — so a tampered manifest crashed the operation rather than being reported. It took a
container run to find, and it was one attribute.

The claim is small and the layer is the unit one on purpose: this needs no model, no manifest, and no
pipeline, so there is no excuse for it to have been discovered anywhere more expensive.
"""

import pytest

from media_mcp.pipelines.models import ModelProfileError
from media_mcp.pipelines.operation import OperationFailure


def test_a_profile_failure_translates_to_a_typed_inference_result() -> None:
    """The regression guard: the translator needs a code *and* a retryability from what it is given."""
    failure = OperationFailure.inference_stage(ModelProfileError("The model profile is unavailable."))

    assert failure.status == "error"
    error = failure.structured_error
    assert error.code == "MODEL_PROFILE_UNAVAILABLE"
    assert error.category == "inference"
    assert error.retryable is False
    assert "unavailable" in error.message


def test_a_profile_failure_is_never_retryable() -> None:
    """A missing manifest, a wrong version, or a checksum that does not match will not fix itself.

    Asserted separately from the translation because it is a different decision: the first is about the
    shape reaching a caller, this is about what the caller should *do*, and a retryable profile failure
    would send a client into a loop that cannot succeed.
    """
    assert ModelProfileError.retryable is False
    assert ModelProfileError("any message").retryable is False


def test_the_translator_reports_the_error_it_was_given_rather_than_a_default() -> None:
    """A hardcoded code here would report every model-stage failure as the same thing."""

    class OtherCodedFailure(RuntimeError):
        code = "ANALYSIS_PROFILE_UNSUPPORTED"
        retryable = False

    failure = OperationFailure.inference_stage(OtherCodedFailure("not installed"))
    assert failure.structured_error.code == "ANALYSIS_PROFILE_UNSUPPORTED"


def test_an_error_missing_its_retryability_is_a_programming_error_not_a_silent_default() -> None:
    """The shape of the original defect, pinned so the translator is never made lenient.

    Defaulting a missing `retryable` to `False` would have hidden the bug and would hide the next one:
    an error class that forgets to declare it is incomplete, and the loud failure is what says so.
    """

    class IncompleteFailure(RuntimeError):
        code = "MODEL_PROFILE_UNAVAILABLE"

    with pytest.raises(AttributeError):
        OperationFailure.inference_stage(
            IncompleteFailure("no retryability declared")  # pyright: ignore[reportArgumentType]  # deliberately incomplete
        )
