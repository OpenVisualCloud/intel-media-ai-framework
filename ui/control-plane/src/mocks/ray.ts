// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import type { RayClusterSummary } from "../types/ray";

/** Editable development baseline. Only mock providers may import this file. */
export const mockRayClusterSummary: RayClusterSummary = {
  clusterStatus: "degraded",
  head: { status: "ready", state: "Available", count: 1 },
  workers: { status: "unavailable", state: "None", count: 0 },
  jobs: { status: "unknown", state: "None", count: 0 },
  note: "The head node is available, but no workers are registered, so distributed execution capacity is limited.",
  operator: {
    name: "KubeRay Operator",
    description: "Kubernetes controller used to manage Ray resources.",
    status: "ready",
  },
};
