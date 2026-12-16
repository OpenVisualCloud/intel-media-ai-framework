// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { ComingSoon } from "../components/ComingSoon";
import { PageHeader } from "../components/PageHeader";

export function PublishingPage() {
  return (
    <>
      <PageHeader title="Publishing" purpose="Governed release of pipelines and platform artifacts." />
      <ComingSoon
        title="Planned for a later milestone"
        description="Validation, approval, signed publishing, promotion and rollback workflows are planned for a later milestone. No publishing action is implemented in V0."
        plannedCapabilities={[
          "Validation",
          "Approval",
          "Signed publishing",
          "Promotion between environments",
          "Rollback",
          "Audit history",
        ]}
      />
    </>
  );
}
