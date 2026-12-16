// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import type { IntegrationCardModel } from "../types/integration";
import { ROUTES } from "../app/routePaths";

/**
 * Editable development baseline. Not product truth.
 * Only mock providers may import this file.
 */
export const mockIntegrations: IntegrationCardModel[] = [
  {
    id: "litellm",
    name: "LiteLLM",
    description: "Model and MCP management",
    status: "ready",
    summary: "3 model backends operational, 1 unavailable",
    enabled: true,
    managementMode: "external-dashboard",
    externalUrlKey: "litellmUrl",
    primaryAction: { label: "Open LiteLLM", type: "open-external" },
    secondaryAction: {
      label: "View details",
      type: "navigate-internal",
      target: ROUTES.modelsMcp,
    },
  },
  {
    id: "flowise",
    name: "Flowise",
    description: "Primary visual pipeline designer",
    status: "ready",
    summary: "Primary Intel Media AI Framework designer workspace",
    enabled: true,
    managementMode: "external-dashboard",
    externalUrlKey: "flowiseUrl",
    primaryAction: { label: "Open Flowise", type: "open-external" },
    secondaryAction: {
      label: "View details",
      type: "navigate-internal",
      target: ROUTES.pipelineDesigner,
    },
  },
  {
    id: "langflow",
    name: "Langflow",
    description: "External pipeline designer",
    status: "external",
    summary: "Not managed by the Intel Media AI Framework deployment",
    enabled: true,
    managementMode: "external-dashboard",
    externalUrlKey: "langflowUrl",
    primaryAction: { label: "Open Langflow", type: "open-external" },
    secondaryAction: {
      label: "View details",
      type: "navigate-internal",
      target: ROUTES.pipelineDesigner,
    },
  },
  {
    id: "data-services",
    name: "Data Services",
    description: "Relational, vector and cache services",
    status: "ready",
    summary: "PostgreSQL / pgvector and Redis summarised in Intel Media AI Framework",
    enabled: true,
    managementMode: "internal-page",
    primaryAction: {
      label: "View details",
      type: "navigate-internal",
      target: ROUTES.dataServices,
    },
  },
  {
    id: "ray",
    name: "Ray",
    description: "Distributed execution",
    status: "degraded",
    summary: "Head node available, no workers",
    enabled: true,
    managementMode: "external-dashboard",
    externalUrlKey: "rayDashboardUrl",
    primaryAction: { label: "Open Ray Dashboard", type: "open-external" },
    secondaryAction: {
      label: "View details",
      type: "navigate-internal",
      target: ROUTES.distributedExecution,
    },
  },
  {
    id: "grafana",
    name: "Grafana",
    description: "Infrastructure metrics and logs",
    status: "ready",
    summary: "Metrics and log dashboards available",
    enabled: true,
    managementMode: "external-dashboard",
    externalUrlKey: "grafanaUrl",
    primaryAction: { label: "Open Grafana", type: "open-external" },
    secondaryAction: {
      label: "View details",
      type: "navigate-internal",
      target: ROUTES.observability,
    },
  },
  {
    id: "langfuse",
    name: "Langfuse",
    description: "LLM traces and model-call analysis",
    status: "ready",
    summary: "Trace collection available",
    enabled: true,
    managementMode: "external-dashboard",
    externalUrlKey: "langfuseUrl",
    primaryAction: { label: "Open Langfuse", type: "open-external" },
    secondaryAction: {
      label: "View details",
      type: "navigate-internal",
      target: ROUTES.observability,
    },
  },
  {
    id: "kubernetes-dashboard",
    name: "Kubernetes Dashboard",
    description: "Optional independent cluster dashboard",
    status: "unavailable",
    summary: "Configured destination currently returns an error response",
    enabled: true,
    managementMode: "external-dashboard",
    externalUrlKey: "kubernetesDashboardUrl",
    primaryAction: { label: "Open Dashboard", type: "open-external" },
  },
];
