import type { ServiceStatus } from "./status";

export type ModelCapability = "LLM" | "Embedding" | "Reranker" | "Router";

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
  /** Unknown when the tool list is not read, as in the live provider. */
  toolCount?: number;
}

export interface McpSummary {
  status: ServiceStatus;
  /** The servers configured by URL. No registry or discovery is implemented. */
  servers: McpServerSummary[];
  /** Where MCP is administered today. */
  managementSurface: string;
  note: string;
}
