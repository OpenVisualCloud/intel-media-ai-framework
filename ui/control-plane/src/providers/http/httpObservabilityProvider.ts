// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import type { ObservabilityService } from "../../services/serviceContracts";
import type { AdvancedComponent, ObservabilityIntegration } from "../../types/observability";
import type { ComponentId } from "./clusterCatalog";
import { getClusterSnapshot, type ClusterSnapshot } from "./clusterSnapshot";
import { readProbedService, readWorkloadComponent } from "./componentStatus";

function workloadFields(snapshot: ClusterSnapshot, id: ComponentId) {
  const reading = readWorkloadComponent(snapshot, id);
  return { status: reading.status, note: reading.summary };
}

/** Live observability stack status, read from workloads and HTTP probes. */
export function createHttpObservabilityProvider(): ObservabilityService {
  return {
    async getObservabilityIntegrations(): Promise<ObservabilityIntegration[]> {
      const snapshot = await getClusterSnapshot();

      return [
        {
          id: "grafana",
          name: "Grafana",
          purpose: "Infrastructure metrics and logs",
          description: "Use Grafana for deeper operational investigation of platform metrics and logs.",
          status: readProbedService(snapshot, "grafana").status,
          externalUrlKey: "grafanaUrl",
        },
        {
          id: "langfuse",
          name: "Langfuse",
          purpose: "LLM traces and model-call analysis",
          description: "Use Langfuse to inspect model calls, latency and token usage for agent runs.",
          status: readProbedService(snapshot, "langfuse").status,
          externalUrlKey: "langfuseUrl",
        },
      ];
    },

    async getAdvancedComponents(): Promise<AdvancedComponent[]> {
      const snapshot = await getClusterSnapshot();

      return [
        {
          id: "prometheus",
          name: "Prometheus",
          role: "Metrics source",
          ...workloadFields(snapshot, "prometheus"),
        },
        {
          id: "alertmanager",
          name: "Alertmanager",
          role: "Alert handling component",
          ...workloadFields(snapshot, "alertmanager"),
        },
        {
          id: "loki",
          name: "Loki",
          role: "Log storage and query backend",
          ...workloadFields(snapshot, "loki"),
        },
        {
          id: "otel-collector",
          name: "OpenTelemetry Collector",
          role: "Telemetry collection component",
          ...workloadFields(snapshot, "otelCollector"),
        },
        {
          id: "minio",
          name: "MinIO",
          role: "Supporting object storage",
          ...workloadFields(snapshot, "minio"),
        },
      ];
    },
  };
}
