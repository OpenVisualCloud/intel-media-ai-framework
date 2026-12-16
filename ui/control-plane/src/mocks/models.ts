// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import type { GatewaySummary, McpSummary, ModelSummary } from "../types/model";

/** Editable development baseline. Only mock providers may import this file. */
export const mockModels: ModelSummary[] = [
  {
    id: "qwen25-coder-14b",
    name: "Qwen 2.5 Coder 14B",
    capability: "LLM",
    backend: "vLLM",
    status: "ready",
  },
  {
    id: "bge-embedding",
    name: "BGE Embedding",
    capability: "Embedding",
    backend: "vLLM",
    status: "ready",
  },
  {
    id: "bge-reranker",
    name: "BGE Reranker",
    capability: "Reranker",
    backend: "vLLM",
    status: "ready",
  },
  {
    id: "qwen3-coder-30b",
    name: "Qwen3 Coder 30B",
    capability: "LLM",
    backend: "vLLM",
    status: "unavailable",
    note: "Listed by the gateway without a live serving backend",
  },
];

export const mockGateway: GatewaySummary = {
  status: "ready",
  summary: "Gateway healthy, database connected",
};

export const mockMcpSummary: McpSummary = {
  status: "not-configured",
  servers: [],
  managementSurface: "LiteLLM",
  note: "MCP server and tool summaries will appear here when integration becomes available.",
};
