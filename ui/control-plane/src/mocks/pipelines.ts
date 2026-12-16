// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import type { DesignerIntegration, PipelineRegistryPlaceholder } from "../types/pipeline";

/** Editable development baseline. Only mock providers may import this file. */
export const mockDesigners: DesignerIntegration[] = [
  {
    id: "flowise",
    name: "Flowise",
    description: "Visual pipeline and agent design workspace",
    role: "primary",
    ownership: "imf-managed",
    status: "ready",
    externalUrlKey: "flowiseUrl",
    note: "Flowise owns graph editing, node configuration and the designer workspace.",
  },
  {
    id: "langflow",
    name: "Langflow",
    description: "Alternative visual pipeline designer",
    role: "optional",
    ownership: "external",
    status: "external",
    externalUrlKey: "langflowUrl",
    note: "Run and maintained outside the Intel Media AI Framework deployment.",
  },
];

export const mockPipelineRegistryPlaceholder: PipelineRegistryPlaceholder = {
  title: "Pipeline and subgraph registry",
  description:
    "Registry summaries, lifecycle metadata and validation status are planned for a later milestone. No registry data is available in V0.",
  plannedFields: [
    "Registered pipelines",
    "Reusable subgraphs",
    "Version",
    "Owner",
    "Lifecycle state",
    "Validation status",
    "Open in designer",
  ],
};
