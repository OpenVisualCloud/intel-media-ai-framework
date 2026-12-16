// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

export const ROUTES = {
  overview: "/",
  modelsMcp: "/models-mcp",
  pipelineDesigner: "/pipeline-designer",
  dataServices: "/data-services",
  distributedExecution: "/distributed-execution",
  observability: "/observability",
  configuration: "/configuration",
  accessControl: "/access-control",
  publishing: "/publishing",
} as const;

export type RoutePath = (typeof ROUTES)[keyof typeof ROUTES];
