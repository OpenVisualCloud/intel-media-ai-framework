// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import type { AdvancedComponent, ObservabilityIntegration } from "../types/observability";

/** Editable development baseline. Only mock providers may import this file. */
export const mockObservabilityIntegrations: ObservabilityIntegration[] = [
  {
    id: "grafana",
    name: "Grafana",
    purpose: "Infrastructure metrics and logs",
    description: "Use Grafana for deeper operational investigation of platform metrics and logs.",
    status: "ready",
    externalUrlKey: "grafanaUrl",
  },
  {
    id: "langfuse",
    name: "Langfuse",
    purpose: "LLM traces and model-call analysis",
    description: "Use Langfuse to inspect model calls, latency and token usage for agent runs.",
    status: "ready",
    externalUrlKey: "langfuseUrl",
  },
];

export const mockAdvancedComponents: AdvancedComponent[] = [
  {
    id: "prometheus",
    name: "Prometheus",
    role: "Metrics source",
    status: "ready",
    note: "Queried by Grafana.",
  },
  {
    id: "alertmanager",
    name: "Alertmanager",
    role: "Alert handling component",
    status: "ready",
  },
  {
    id: "loki",
    name: "Loki",
    role: "Log storage and query backend",
    status: "ready",
  },
  {
    id: "otel-collector",
    name: "OpenTelemetry Collector",
    role: "Telemetry collection component",
    status: "ready",
  },
  {
    id: "minio",
    name: "MinIO",
    role: "Supporting object storage",
    status: "ready",
  },
];
