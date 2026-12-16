// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import type { ServiceStatus } from "./status";

export type ModelCapability = "LLM" | "Embedding" | "Reranker" | "Audio" | "Router";

export interface ModelSummary {
  id: string;
  name: string;
  capability: ModelCapability;
  /** Serving backend, e.g. vLLM. Represented as a backend, not a dashboard. */
  backend: string;
  status: ServiceStatus;
  note?: string;
}

/** The LiteLLM gateway itself, as opposed to the models behind it. */
export interface GatewaySummary {
  status: ServiceStatus;
  summary?: string;
}

/**
 * MCP Server: hosts and exposes tools.
 * MCP Tool: an individual callable capability exposed by a server.
 */
export interface McpServerSummary {
  id: string;
  name: string;
  status: ServiceStatus;
  summary?: string;
  /** Unknown when the tool list could not be read, or the server is not in LiteLLM. */
  toolCount?: number;
}

export interface McpSummary {
  status: ServiceStatus;
  /** Servers registered in LiteLLM, plus shipped servers configured by URL. */
  servers: McpServerSummary[];
  /** Where MCP is administered today. */
  managementSurface: string;
  note: string;
}
