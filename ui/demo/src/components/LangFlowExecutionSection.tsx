// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { useState } from "react";
import { formatMs } from "../api/traces";
import type { ExecutionReport, ExecutionSpan } from "../types/demo";

type LangFlowExecutionSectionProps = {
  executionReport: ExecutionReport | null;
};

export default function LangFlowExecutionSection({ executionReport }: LangFlowExecutionSectionProps) {
  return (
    <section className="p-3">
      <p className="text-sm text-slate-500">Filtered operational information for the last request.</p>

      <div className="mt-3 rounded-md border border-slate-200 bg-slate-50/60 p-3">
        {!executionReport ? (
          <p className="text-sm text-slate-400">LangFlow execution details will appear here after a request is run.</p>
        ) : (
          <>
            <dl className="grid grid-cols-1 gap-x-4 gap-y-2 text-sm sm:grid-cols-2">
              <ReportItem label="Workflow" value={executionReport.workflow ?? "—"} />
              <ReportItem label="Execution status" value={executionReport.status ?? "—"} />
              <ReportItem
                label="Agents or components triggered"
                value={executionReport.components?.join(", ") || "—"}
              />
              <ReportItem label="MCP tools or servers called" value={executionReport.tools?.join(", ") || "—"} />
              <div className="min-w-0 sm:col-span-2">
                <dt className="text-xs font-medium text-slate-500">Relevant metrics</dt>
                <dd className="text-slate-800">
                  {executionReport.metrics && Object.keys(executionReport.metrics).length > 0 ? (
                    <ul className="mt-1 space-y-0.5">
                      {Object.entries(executionReport.metrics).map(([key, value]) => (
                        <li key={key} className="break-words">
                          {key}: {value}
                        </li>
                      ))}
                    </ul>
                  ) : (
                    "—"
                  )}
                </dd>
              </div>
            </dl>

            {executionReport.spans && executionReport.spans.length > 0 && (
              <div className="mt-4 border-t border-slate-200 pt-3">
                <p className="text-xs font-medium text-slate-500">Execution trace</p>
                <ul className="mt-2 space-y-0.5">
                  {executionReport.spans.map((span) => (
                    <SpanNode key={span.id} span={span} depth={0} />
                  ))}
                </ul>
              </div>
            )}

            {executionReport.degraded && (
              <p className="mt-3 text-xs text-slate-400">
                Trace data was unavailable, so this report was derived from the run output and omits timings.
              </p>
            )}
          </>
        )}
      </div>
    </section>
  );
}

/** Colour and label per span kind, so the tool calls stand out in the tree. */
const SPAN_STYLES: Record<string, { label: string; className: string }> = {
  flow: { label: "flow", className: "bg-indigo-100 text-indigo-700" },
  agent: { label: "agent", className: "bg-amber-100 text-amber-800" },
  tool: { label: "tool", className: "bg-emerald-100 text-emerald-800" },
  llm: { label: "llm", className: "bg-sky-100 text-sky-800" },
  retriever: { label: "retriever", className: "bg-slate-200 text-slate-700" },
  embedding: { label: "embedding", className: "bg-slate-200 text-slate-700" },
  parser: { label: "parser", className: "bg-slate-200 text-slate-700" },
  chain: { label: "step", className: "bg-slate-100 text-slate-600" },
};

function SpanNode({ span, depth }: { span: ExecutionSpan; depth: number }) {
  // Sub-graphs and agents carry the interesting work, so they start open.
  const [open, setOpen] = useState(span.type === "flow" || span.type === "agent" || depth === 0);
  const hasChildren = span.children.length > 0;
  const style = SPAN_STYLES[span.type] ?? SPAN_STYLES.chain;

  return (
    <li>
      <div
        className="flex min-w-0 items-center gap-2 rounded px-1 py-0.5 hover:bg-white"
        style={{ paddingLeft: `${depth * 14 + 4}px` }}
      >
        {hasChildren ? (
          <button
            type="button"
            onClick={() => setOpen((value) => !value)}
            aria-expanded={open}
            aria-label={open ? `Collapse ${span.name}` : `Expand ${span.name}`}
            className="w-3 shrink-0 text-xs text-slate-400 hover:text-slate-700"
          >
            {open ? "▾" : "▸"}
          </button>
        ) : (
          <span className="w-3 shrink-0" />
        )}

        <span className={`shrink-0 rounded px-1.5 py-0.5 text-[10px] font-medium ${style.className}`}>
          {style.label}
        </span>

        <span className="truncate text-sm text-slate-800" title={spanTitle(span)}>
          {span.name}
        </span>

        {span.status === "error" && <span className="shrink-0 text-xs font-medium text-red-600">failed</span>}

        <span className="ml-auto shrink-0 text-xs tabular-nums text-slate-500">{formatMs(span.latencyMs)}</span>

        {span.tokens !== undefined && (
          <span className="shrink-0 text-xs tabular-nums text-slate-400">{span.tokens.toLocaleString()} tok</span>
        )}
      </div>

      {span.error && (
        <p className="break-words text-xs text-red-600" style={{ paddingLeft: `${depth * 14 + 24}px` }}>
          {span.error}
        </p>
      )}

      {hasChildren && open && (
        <ul className="space-y-0.5">
          {span.children.map((child) => (
            <SpanNode key={child.id} span={child} depth={depth + 1} />
          ))}
        </ul>
      )}
    </li>
  );
}

/** Tool arguments, shown on hover so the row itself stays readable. */
function spanTitle(span: ExecutionSpan): string {
  if (span.type !== "tool" || span.inputs === undefined) {
    return span.modelName ?? span.name;
  }
  try {
    return `${span.name}(${JSON.stringify(span.inputs)})`;
  } catch {
    return span.name;
  }
}

function ReportItem({ label, value }: { label: string; value: string }) {
  return (
    <div className="min-w-0">
      <dt className="text-xs font-medium text-slate-500">{label}</dt>
      <dd className="break-words text-slate-800">{value}</dd>
    </div>
  );
}
