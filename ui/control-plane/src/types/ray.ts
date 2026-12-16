// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import type { ServiceStatus } from "./status";

export interface RayNodeSummary {
  status: ServiceStatus;
  /** Human readable state, e.g. "Available". */
  state: string;
  count?: number;
}

export interface RayClusterSummary {
  clusterStatus: ServiceStatus;
  head: RayNodeSummary;
  workers: RayNodeSummary;
  jobs: RayNodeSummary;
  note: string;
  /** Supporting infrastructure detail, not an admin destination. */
  operator: {
    name: string;
    description: string;
    status: ServiceStatus;
  };
}
