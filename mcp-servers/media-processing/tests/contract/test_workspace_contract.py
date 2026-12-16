# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from base64 import urlsafe_b64decode

from media_mcp.execution import LocalExecutionContextProvider, VerifiedIdentity


def test_workspace_handle_is_opaque_and_serializable(tmp_path) -> None:
    identity = VerifiedIdentity(principal_id="developer", tenant_id="local")
    context = LocalExecutionContextProvider().provision(identity, tmp_path)

    encoded = context.workspace_handle.workspace_id
    decoded = urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))
    round_tripped = type(context.workspace_handle).model_validate_json(context.workspace_handle.model_dump_json())

    assert len(decoded) >= 16
    assert identity.principal_id not in encoded
    assert identity.tenant_id not in encoded
    assert str(tmp_path) not in encoded
    assert round_tripped == context.workspace_handle
