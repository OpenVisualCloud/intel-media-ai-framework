// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { ComingSoon } from "../components/ComingSoon";
import { PageHeader } from "../components/PageHeader";

export function AccessControlPage() {
  return (
    <>
      <PageHeader
        title="Access Control"
        purpose="Identity and authorisation management for the Intel Media AI Framework Control Plane."
      />
      <ComingSoon
        title="Planned for a later milestone"
        description="Identity, authentication, RBAC and ABAC management are planned for a later milestone. No authorisation workflow is implemented in V0."
        plannedCapabilities={[
          "Identity and authentication",
          "Role-based access control (RBAC)",
          "Attribute-based access control (ABAC)",
          "Policy and permission review",
        ]}
      />
    </>
  );
}
