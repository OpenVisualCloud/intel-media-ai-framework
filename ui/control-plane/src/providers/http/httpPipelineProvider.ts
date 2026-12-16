// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import type { PipelineService } from "../../services/serviceContracts";
import type { DesignerIntegration, PipelineRegistryPlaceholder } from "../../types/pipeline";
import { getClusterSnapshot } from "./clusterSnapshot";
import { langflowStatus, shownOnPlatform, readProbeOnly, readProbedService } from "./componentStatus";

/** Live pipeline designer status. */
export function createHttpPipelineProvider(): PipelineService {
  return {
    async getDesigners(): Promise<DesignerIntegration[]> {
      const snapshot = await getClusterSnapshot();
      const flowise = readProbedService(snapshot, "flowise");
      const langflow = readProbeOnly(snapshot, "langflow");

      const items: DesignerIntegration[] = [
        {
          id: "flowise",
          name: "Flowise",
          description: "Visual pipeline and agent design workspace",
          role: "primary",
          ownership: "imf-managed",
          status: flowise.status,
          externalUrlKey: "flowiseUrl",
          note: flowise.summary,
        },
        {
          id: "langflow",
          name: "Langflow",
          description: "Alternative visual pipeline designer",
          role: "optional",
          ownership: "external",
          status: langflowStatus(),
          externalUrlKey: "langflowUrl",
          note: `Run and maintained outside the Intel Media AI Framework deployment. ${langflow.summary}.`,
        },
      ];
      return items.filter(shownOnPlatform);
    },

    async getRegistryPlaceholder(): Promise<PipelineRegistryPlaceholder> {
      return {
        title: "Pipeline and subgraph registry",
        description:
          "Registry summaries, lifecycle metadata and validation status are planned for a later milestone. No registry API is exposed by the designers today.",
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
    },
  };
}
