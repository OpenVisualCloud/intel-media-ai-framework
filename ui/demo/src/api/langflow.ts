// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { splitThinkingContent } from "../thinking";
import { staleFlowHint, withFlow } from "./flow";
import { collectOutputs, getOutputLabels } from "./outputs";
import { extractSearchResults, type SearchExtraction } from "./search";
import { readNdjson } from "./stream";
import { fallbackExecutionReport, fetchExecutionReport } from "./traces";
import type { AgentStep, ExecutionReport, FrameResult } from "../types/demo";

export type RunFlowInput = {
  sessionId: string;
  query: string;
  video?: File | null;
};

export type RunFlowResult = {
  answer: string;
  reasoning?: string | null;
  frames?: FrameResult[];
  /** Hits recovered for this run, plus whether a search ran at all. */
  search: SearchExtraction;
  executionReport?: ExecutionReport;
  /** Every non-empty component output, including sub-graph agent outputs. */
  steps?: AgentStep[];
};

/**
 * The dev server proxies this path to
 * POST {LANGFLOW_URL}/api/v1/run/{flow} and injects the API key, where {flow}
 * is the one picked in the header or else LANGFLOW_FLOW_ID,
 * so no credentials are present in browser code. See vite.config.ts.
 */
const RUN_ENDPOINT = "/langflow/run";

export async function runLangFlow(input: RunFlowInput, signal?: AbortSignal): Promise<RunFlowResult> {
  const response = await fetch(withFlow(RUN_ENDPOINT), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal,
    body: JSON.stringify(buildRunBody(input)),
  });

  if (!response.ok) {
    const detail = await response.text().catch(() => "");
    throw new Error(
      `LangFlow request failed (${response.status}). ${detail.slice(0, 300)}${staleFlowHint(response.status)}`,
    );
  }

  const payload: unknown = await response.json();
  return normalizeRunResult(input, payload, payload, signal);
}

/**
 * `debug` returns one entry per executed component instead of only the final
 * chat output, which is the only way sub-graph (Run Flow) agent outputs are
 * exposed by the API.
 */
function buildRunBody(input: RunFlowInput) {
  return {
    output_type: "debug",
    input_type: "chat",
    input_value: input.query,
    session_id: input.sessionId,
  };
}

/**
 * Maps the raw LangFlow payload onto the UI-owned result shape. Extend this
 * function as the flow starts returning frames, search results or metrics.
 */
async function normalizeRunResult(
  input: RunFlowInput,
  payload: unknown,
  searchSource: unknown = payload,
  signal?: AbortSignal,
): Promise<RunFlowResult> {
  const query = input.query;
  const labels = await getOutputLabels();
  const collected = collectOutputs(payload, labels);
  const normalizedQuery = query.trim();
  const rawAnswer = pickAnswer(collected, normalizedQuery);
  const { reasoning, answer } = splitThinkingContent(rawAnswer);

  // Keep only genuine intermediate work: drop the components that merely pass
  // the query through and the ones that repeat the final answer verbatim.
  const seen = new Set([normalizedQuery, rawAnswer]);
  const steps = collected.filter((step) => {
    if (seen.has(step.text)) return false;
    seen.add(step.text);
    return true;
  });

  const traced = await fetchExecutionReport(input.sessionId, signal).catch(() => null);

  // The trace is read before the tool outputs are extracted because it is the
  // only source that sees inside a sub-graph: when the agent is reached through
  // `Run Flow`, its tool output never reaches the run payload.
  const sources = [searchSource, traced];
  const search = extractSearchResults(sources);
  const finalAnswer = answer || "LangFlow returned an empty response.";

  return {
    answer: finalAnswer,
    reasoning,
    steps,
    search: noteMissingSearchTrace(search, traced),
    executionReport: traced ?? fallbackExecutionReport(searchSource, steps),
  };
}

/**
 * Without the trace there is no way to tell a run that never searched from one
 * whose search could not be read, because the run payload records neither. So
 * the uncertainty is stated rather than resolved: silence is what made the
 * panel look healthy while it was broken.
 */
function noteMissingSearchTrace(search: SearchExtraction, traced: ExecutionReport | null): SearchExtraction {
  if (traced !== null || search.searched || search.results.length > 0) {
    return search;
  }

  return {
    ...search,
    problem: MISSING_TRACE + "If this query ran a search, its results could " + "not be retrieved.",
  };
}

const MISSING_TRACE = "The execution trace was unavailable, and the LangFlow response carries no " + "tool output. ";

/**
 * The final reply is the longest chat output that is not simply the router
 * echoing the user's query back.
 */
function pickAnswer(steps: AgentStep[], normalizedQuery: string): string {
  const candidates = steps.filter(
    (step) => (step.componentId ?? "").startsWith("ChatOutput-") && step.text !== normalizedQuery,
  );

  const pool = candidates.length > 0 ? candidates : steps;
  let best = "";
  for (const step of pool) {
    if (step.text.length > best.length) best = step.text;
  }
  return best;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

export type RunFlowStreamHandlers = {
  /** Called whenever an intermediate agent message is added or updated. */
  onStep: (steps: AgentStep[]) => void;
};

/**
 * Streaming variant of {@link runLangFlow}. The flow reports progress as
 * newline-delimited JSON events while sub-graphs execute, which lets the UI
 * show which agent is working instead of waiting for the whole run.
 *
 * Falls back to the non-streaming request if the server does not return a
 * readable stream.
 */
export async function runLangFlowStream(
  input: RunFlowInput,
  handlers: RunFlowStreamHandlers,
  signal?: AbortSignal,
): Promise<RunFlowResult> {
  // Warm the label cache while the flow runs.
  void getOutputLabels();

  const response = await fetch(withFlow(`${RUN_ENDPOINT}?stream=true`), {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    },
    signal,
    body: JSON.stringify(buildRunBody(input)),
  });

  if (!response.ok) {
    const detail = await response.text().catch(() => "");
    throw new Error(
      `LangFlow request failed (${response.status}). ${detail.slice(0, 300)}${staleFlowHint(response.status)}`,
    );
  }

  if (!response.body) {
    return runLangFlow(input, signal);
  }

  // Messages are keyed by id: LangFlow re-sends the same id as a message grows.
  const steps = new Map<string, AgentStep>();
  // Tool calls and their outputs arrive as `log` events ("Tool Start" /
  // "Tool End") rather than in the run result, so they are kept, with the
  // agent messages, for the search extractor.
  const rawMessages: unknown[] = [];
  let finalResult: unknown;
  let sawStreamEvent = false;

  for await (const event of readNdjson(response.body, signal)) {
    if (!isRecord(event)) continue;

    // A server that ignores `stream=true` replies with a single RunResponse.
    if (typeof event.event !== "string") {
      if (Array.isArray(event.outputs)) finalResult = event;
      continue;
    }

    sawStreamEvent = true;

    if (event.event === "add_message") {
      rawMessages.push(event.data);
      const step = toAgentStep(event.data);
      if (step) {
        steps.set(step.id, step);
        handlers.onStep([...steps.values()]);
      }
      continue;
    }

    if (event.event === "log") {
      rawMessages.push(event.data);
      continue;
    }

    if (event.event === "token") {
      const data = isRecord(event.data) ? event.data : undefined;
      const id = typeof data?.id === "string" ? data.id : undefined;
      const chunk = typeof data?.chunk === "string" ? data.chunk : "";
      const existing = id ? steps.get(id) : undefined;
      if (existing && chunk) {
        steps.set(id!, { ...existing, text: existing.text + chunk });
        handlers.onStep([...steps.values()]);
      }
      continue;
    }

    if (event.event === "end") {
      const data = isRecord(event.data) ? event.data : undefined;
      finalResult = data?.result;
    }
  }

  if (finalResult === undefined) {
    throw new Error(
      sawStreamEvent ? "LangFlow stream ended without a result." : "LangFlow returned an unrecognised response.",
    );
  }

  return normalizeRunResult(input, finalResult, { result: finalResult, messages: rawMessages }, signal);
}

function toAgentStep(data: unknown): AgentStep | null {
  if (!isRecord(data)) return null;

  // The user's own message is echoed back; it is already in the chat history.
  if (data.sender === "User") return null;

  const id = typeof data.id === "string" ? data.id : null;
  if (!id) return null;

  const properties = isRecord(data.properties) ? data.properties : undefined;
  const source = isRecord(properties?.source) ? properties.source : undefined;
  const agent =
    (typeof source?.display_name === "string" && source.display_name) ||
    (typeof data.sender_name === "string" && data.sender_name) ||
    "Agent";

  return {
    id,
    agent,
    text: typeof data.text === "string" ? data.text : "",
  };
}
