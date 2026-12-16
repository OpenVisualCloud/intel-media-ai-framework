// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import type { AgentStep, ExecutionReport, ExecutionSpan, ExecutionSpanStatus, ExecutionSpanType } from "../types/demo";

/**
 * Builds the execution report from LangFlow's tracing tables.
 *
 * A single query produces one trace per flow: the master flow and, when the
 * router hands over, the sub-graph it invoked. They are separate traces that
 * share the session id, so they are fetched together and re-joined here: the
 * sub-graph trace becomes a child of the master's `Run Flow` span, which is the
 * component that invoked it. The result is one tree covering
 * router -> sub-graph -> agent -> MCP tool.
 *
 * Traces are written when a flow finishes, so a run that has only just returned
 * may not be indexed yet; the fetch is retried briefly before giving up.
 */
const TRACES_ENDPOINT = "/langflow/traces";

/** Traces are usually visible immediately, but the write is not synchronous. */
const RETRY_DELAYS_MS = [0, 400, 1200, 2500, 4000];

/**
 * The master flow and the sub-graph it calls start within a second of each
 * other, so traces this close together belong to the same query.
 */
const SAME_RUN_WINDOW_MS = 10_000;

/**
 * Trace ids already attributed to an earlier query of the session.
 *
 * Runs cannot be selected by comparing trace timestamps against the browser
 * clock: LangFlow writes naive timestamps from the server's own clock, which is
 * neither the browser's zone nor necessarily in step with it. Ordering between
 * traces is still reliable, since they all come from that one clock, so the
 * current run is identified as the traces that were not there before.
 */
const seenTraces = new Map<string, Set<string>>();

export async function fetchExecutionReport(sessionId: string, signal?: AbortSignal): Promise<ExecutionReport | null> {
  const alreadySeen = seenTraces.get(sessionId) ?? new Set<string>();

  for (const delay of RETRY_DELAYS_MS) {
    if (delay > 0) await sleep(delay, signal);
    const summaries = await listTraces(sessionId, alreadySeen, signal);
    if (summaries.length === 0) continue;

    const traces = await Promise.all(summaries.map((summary) => readTrace(summary.id, signal)));
    const report = buildReport(
      summaries,
      traces.filter((trace): trace is TraceDetail => trace !== null),
    );
    if (!report) continue;

    for (const summary of summaries) alreadySeen.add(summary.id);
    seenTraces.set(sessionId, alreadySeen);
    return report;
  }

  return null;
}

/** Forgets a session's traces, so a new session starts from a clean slate. */
export function resetTraceHistory(sessionId?: string): void {
  if (sessionId === undefined) seenTraces.clear();
  else seenTraces.delete(sessionId);
}

type TraceSummary = {
  id: string;
  name: string;
  flowId: string;
  status: ExecutionSpanStatus;
  startTime: string | null;
  totalLatencyMs: number;
  totalTokens: number;
};

type TraceDetail = TraceSummary & { spans: ExecutionSpan[] };

async function listTraces(sessionId: string, alreadySeen: Set<string>, signal?: AbortSignal): Promise<TraceSummary[]> {
  const params = new URLSearchParams({ session_id: sessionId, size: "50" });

  const response = await fetchJson(`${TRACES_ENDPOINT}?${params}`, signal);
  if (!isRecord(response)) return [];
  const raw = Array.isArray(response.traces) ? response.traces : [];

  const summaries = raw.map(toTraceSummary).filter((trace): trace is TraceSummary => trace !== null);

  // Traces carried over from earlier queries of this session are not part of
  // the current run. An empty result means the run is not indexed yet, which
  // the caller retries; reporting the leftovers would describe the wrong query.
  const candidates = summaries.filter((trace) => !alreadySeen.has(trace.id));
  if (candidates.length === 0) return [];

  // Several queries can land between two fetches, so the newest group wins.
  const ordered = sortByStart(candidates);
  const newest = parseLocalTime(ordered[ordered.length - 1].startTime);
  if (newest === null) return ordered;

  return ordered.filter((trace) => {
    const started = parseLocalTime(trace.startTime);
    return started === null || newest - started <= SAME_RUN_WINDOW_MS;
  });
}

/** Oldest first, so the master flow leads. */
function sortByStart(traces: TraceSummary[]): TraceSummary[] {
  return [...traces].sort((a, b) => (parseLocalTime(a.startTime) ?? 0) - (parseLocalTime(b.startTime) ?? 0));
}

async function readTrace(traceId: string, signal?: AbortSignal): Promise<TraceDetail | null> {
  const payload = await fetchJson(`${TRACES_ENDPOINT}/${encodeURIComponent(traceId)}`, signal);
  const summary = toTraceSummary(payload);
  if (!summary || !isRecord(payload)) return null;

  const spans = Array.isArray(payload.spans) ? payload.spans : [];
  return {
    ...summary,
    spans: spans.map(toSpan).filter((span): span is ExecutionSpan => span !== null),
  };
}

/**
 * The master trace is the root; every other trace is a sub-graph invoked by it
 * and is nested under the `Run Flow` span that triggered it.
 */
function buildReport(summaries: TraceSummary[], traces: TraceDetail[]): ExecutionReport | null {
  if (traces.length === 0) return null;

  const byId = new Map(traces.map((trace) => [trace.id, trace]));
  const ordered = summaries
    .map((summary) => byId.get(summary.id))
    .filter((trace): trace is TraceDetail => trace !== undefined);
  if (ordered.length === 0) return null;

  const [root, ...subGraphs] = ordered;
  const subGraphSpans = subGraphs.map(traceAsSpan);
  const spans = attachSubGraphs(root.spans, subGraphSpans);

  const flat = flatten(spans);
  const failed = flat.filter((span) => span.status === "error");
  const tools = unique(flat.filter((span) => span.type === "tool").map((span) => span.name));
  const components = unique(
    flat.filter((span) => span.type === "agent" || span.type === "flow").map((span) => span.name),
  );
  const models = unique(flat.map((span) => span.modelName).filter((model): model is string => !!model));

  const totalTokens = ordered.reduce((sum, trace) => sum + trace.totalTokens, 0);
  const toolMs = flat.filter((span) => span.type === "tool").reduce((sum, span) => sum + span.latencyMs, 0);
  const llmMs = flat.filter((span) => span.type === "llm").reduce((sum, span) => sum + span.latencyMs, 0);

  const metrics: Record<string, string | number> = {
    "Total duration": formatMs(root.totalLatencyMs),
  };
  if (llmMs > 0) metrics["Model time"] = formatMs(llmMs);
  if (toolMs > 0) metrics["Tool time"] = formatMs(toolMs);
  if (totalTokens > 0) metrics.Tokens = totalTokens.toLocaleString();
  metrics["Tool calls"] = flat.filter((span) => span.type === "tool").length;
  if (models.length > 0) metrics.Models = models.join(", ");

  return {
    status: failed.length > 0 ? "Failed" : titleCase(root.status),
    workflow: flowName(root.name),
    components: components.length > 0 ? components : [flowName(root.name)],
    tools,
    metrics,
    spans,
  };
}

/** A sub-graph trace, presented as one span holding the flow's own spans. */
function traceAsSpan(trace: TraceDetail): ExecutionSpan {
  return {
    id: trace.id,
    name: flowName(trace.name),
    type: "flow",
    status: trace.status,
    latencyMs: trace.totalLatencyMs,
    tokens: trace.totalTokens > 0 ? trace.totalTokens : undefined,
    children: trace.spans,
  };
}

/**
 * Places the sub-graph under the component that called it. The master flow
 * invokes sub-graphs through `Run Flow`; if that span is absent the sub-graphs
 * are appended so they are never dropped.
 */
function attachSubGraphs(spans: ExecutionSpan[], subGraphs: ExecutionSpan[]): ExecutionSpan[] {
  if (subGraphs.length === 0) return spans;

  const index = spans.findIndex((span) => /run flow/i.test(span.name));
  if (index === -1) return [...spans, ...subGraphs];

  return spans.map((span, position) =>
    position === index ? { ...span, children: [...span.children, ...subGraphs] } : span,
  );
}

const SPAN_TYPES = new Set<ExecutionSpanType>([
  "chain",
  "llm",
  "tool",
  "retriever",
  "embedding",
  "parser",
  "agent",
  "flow",
]);

function toSpan(raw: unknown): ExecutionSpan | null {
  if (!isRecord(raw)) return null;
  const id = typeof raw.id === "string" ? raw.id : null;
  const name = typeof raw.name === "string" ? raw.name : null;
  if (!id || !name) return null;

  const children = (Array.isArray(raw.children) ? raw.children : [])
    .map(toSpan)
    .filter((span): span is ExecutionSpan => span !== null);

  const type =
    typeof raw.type === "string" && SPAN_TYPES.has(raw.type as ExecutionSpanType)
      ? (raw.type as ExecutionSpanType)
      : "chain";

  const span: ExecutionSpan = {
    id,
    name,
    type,
    status: toStatus(raw.status),
    latencyMs: typeof raw.latencyMs === "number" ? raw.latencyMs : 0,
    modelName: typeof raw.modelName === "string" ? raw.modelName : undefined,
    tokens: totalTokensOf(raw.tokenUsage),
    error: typeof raw.error === "string" ? raw.error : undefined,
    inputs: type === "tool" ? raw.inputs : undefined,
    outputs: type === "tool" ? raw.outputs : undefined,
    children: collapse(children),
  };

  return span;
}

/**
 * LangChain wraps every agent step in an unnamed `Chain` span, which buries the
 * interesting work several levels deep. A generic chain that only forwards to
 * its children is replaced by them, so an agent lists its model calls and tool
 * calls directly.
 */
function collapse(spans: ExecutionSpan[]): ExecutionSpan[] {
  const result: ExecutionSpan[] = [];
  for (const span of spans) {
    const generic = span.type === "chain" && /^chain$/i.test(span.name) && span.status !== "error";

    if (generic && span.children.length > 0) {
      result.push(...span.children);
      continue;
    }
    // An empty wrapper carries no information at all.
    if (generic && span.children.length === 0) continue;

    result.push(span);
  }
  return result;
}

function toTraceSummary(raw: unknown): TraceSummary | null {
  if (!isRecord(raw)) return null;
  const id = typeof raw.id === "string" ? raw.id : null;
  if (!id) return null;

  return {
    id,
    name: typeof raw.name === "string" ? raw.name : "Flow",
    flowId: typeof raw.flowId === "string" ? raw.flowId : "",
    status: toStatus(raw.status),
    startTime: typeof raw.startTime === "string" ? raw.startTime : null,
    totalLatencyMs: typeof raw.totalLatencyMs === "number" ? raw.totalLatencyMs : 0,
    totalTokens: typeof raw.totalTokens === "number" ? raw.totalTokens : 0,
  };
}

function toStatus(value: unknown): ExecutionSpanStatus {
  return value === "ok" || value === "error" ? value : "unset";
}

function totalTokensOf(value: unknown): number | undefined {
  if (!isRecord(value)) return undefined;
  const total = value.totalTokens ?? value.total_tokens;
  return typeof total === "number" && total > 0 ? total : undefined;
}

function flatten(spans: ExecutionSpan[]): ExecutionSpan[] {
  return spans.flatMap((span) => [span, ...flatten(span.children)]);
}

/** `Default_Media_Curation_Flow - a34313ec-...` -> `Default_Media_Curation_Flow` */
function flowName(name: string): string {
  return name.split(/\s-\s(?=[0-9a-f-]{36}$)/)[0].trim() || name;
}

export function formatMs(ms: number): string {
  if (ms < 1000) return `${Math.round(ms)} ms`;
  if (ms < 60_000) return `${(ms / 1000).toFixed(1)} s`;
  const minutes = Math.floor(ms / 60_000);
  const seconds = Math.round((ms % 60_000) / 1000);
  return `${minutes}m ${seconds}s`;
}

function titleCase(value: string): string {
  return value.charAt(0).toUpperCase() + value.slice(1);
}

function unique(values: string[]): string[] {
  return [...new Set(values.filter((value) => value.trim().length > 0))];
}

/**
 * Trace timestamps are only ever compared with each other, never with the
 * browser clock: the value is naive and written from the server's clock, whose
 * zone and setting are unknown. Relative ordering is unaffected by that.
 */
function parseLocalTime(value: string | null): number | null {
  if (!value) return null;
  const parsed = Date.parse(value);
  return Number.isNaN(parsed) ? null : parsed;
}

async function fetchJson(url: string, signal?: AbortSignal): Promise<unknown> {
  try {
    const response = await fetch(url, { signal });
    if (!response.ok) return null;
    return await response.json();
  } catch {
    return null;
  }
}

function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(new DOMException("Aborted", "AbortError"));
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

/**
 * Execution report derived from the run payload alone.
 *
 * Used when tracing is unavailable: it recovers the tool calls and the agents
 * that made them from the message content blocks, so the tab is never empty,
 * and marks itself degraded because latency and token counts are missing.
 */
export function fallbackExecutionReport(payload: unknown, steps: AgentStep[]): ExecutionReport {
  const tools = collectToolNames(payload);
  const components = [...new Set(steps.map((step) => step.agent))];

  return {
    status: "Completed",
    components,
    tools,
    metrics: tools.length > 0 ? { "Tool calls": tools.length } : undefined,
    degraded: true,
  };
}

/** Names of every `tool_use` block anywhere in the payload, in order. */
function collectToolNames(payload: unknown): string[] {
  const names: string[] = [];
  const visited = new Set<object>();

  const walk = (value: unknown, depth: number): void => {
    if (depth > 30 || !isRecord(value)) return;

    if (Array.isArray(value)) {
      for (const entry of value) walk(entry, depth + 1);
      return;
    }

    if (visited.has(value)) return;
    visited.add(value);

    if (value.type === "tool_use" && typeof value.name === "string") {
      names.push(value.name);
    }

    for (const entry of Object.values(value)) walk(entry, depth + 1);
  };

  walk(payload, 0);
  return [...new Set(names)];
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}
