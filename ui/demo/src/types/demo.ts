// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

export type AgentStep = {
  id: string;
  agent: string;
  text: string;
  /** LangFlow component that produced this output, when known. */
  componentId?: string;
};

export type ChatMessage = {
  id: string;
  role: "user" | "assistant";
  content: string;
  reasoning?: string | null;
  /** Intermediate agent messages captured while the flow was running. */
  steps?: AgentStep[];
  /** True while the flow is still streaming into this message. */
  pending?: boolean;
};

export type FrameResult = {
  id: string;
  imageUrl?: string;
  timestamp?: number;
  caption?: string;
  entities?: string[];
  /** Size of the frame file on disk, when known. */
  sizeBytes?: number;
  /** Curation job that indexed the frame. */
  run?: string;
  /** The frame's search-index row, shown in the JSON tab. */
  record?: unknown;
};

export type SearchResult = {
  id: string;
  imageUrl?: string;
  timestamp?: number;
  text: string;
  /** Fused frame caption, for a frame hit. */
  caption?: string;
  /** Spoken words, for a transcript hit. */
  transcript?: string;
  /** Object-detection labels for the frame. */
  labels?: string[];
  /** Hybrid retrieval (reciprocal rank fusion) score; small, relative only. */
  retrievalScore?: number;
  /** Cross-encoder score used for the final ordering, 0-1. */
  rerankScore?: number;
};

export type ExecutionSpanType = "chain" | "llm" | "tool" | "retriever" | "embedding" | "parser" | "agent" | "flow";

export type ExecutionSpanStatus = "unset" | "ok" | "error";

/** One step of the run, as recorded by LangFlow tracing. */
export type ExecutionSpan = {
  id: string;
  name: string;
  type: ExecutionSpanType;
  status: ExecutionSpanStatus;
  latencyMs: number;
  /** Model behind an `llm` span. */
  modelName?: string;
  /** Total tokens attributed to this span. */
  tokens?: number;
  error?: string;
  /** Tool arguments, shown for `tool` spans. */
  inputs?: unknown;
  /**
   * Tool return value, kept for `tool` spans. Tracing is the only channel that
   * reports what a tool inside a sub-graph returned, so the search extractor
   * reads its hits from here when the run payload carries none.
   */
  outputs?: unknown;
  children: ExecutionSpan[];
};

export type ExecutionReport = {
  status?: string;
  workflow?: string;
  components?: string[];
  tools?: string[];
  metrics?: Record<string, string | number>;
  /** Router, sub-graph, agent and MCP tool calls as a single tree. */
  spans?: ExecutionSpan[];
  /** Set when the trace tree could not be read and the run payload was used. */
  degraded?: boolean;
};

export type DemoState = {
  sessionId: string;
  videoDuration: number | null;
  messages: ChatMessage[];
  frames: FrameResult[];
  executionReport: ExecutionReport | null;
  response: string;
  searchResults: SearchResult[];
  isExecuting: boolean;
};
