// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import type { IntegrationUrlKey } from "./integration";
import type { ServiceStatus } from "./status";

export interface ObservabilityIntegration {
  id: string;
  name: string;
  /** Distinct role label, e.g. "Infrastructure metrics and logs". */
  purpose: string;
  description: string;
  status: ServiceStatus;
  externalUrlKey: IntegrationUrlKey;
}

/** Supporting components. Secondary detail, no primary Open action in V0. */
export interface AdvancedComponent {
  id: string;
  name: string;
  role: string;
  status: ServiceStatus;
  note?: string;
}
