// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import type { ServiceStatus } from "../types/status";
import { STATUS_LABELS, normalizeStatus } from "../types/status";

/**
 * Central status presentation. Colour is never the only signal: the text label
 * is always rendered alongside the indicator dot.
 */
const STATUS_STYLES: Record<ServiceStatus, { chip: string; dot: string }> = {
  ready: {
    chip: "bg-emerald-50 text-emerald-800 ring-emerald-200",
    dot: "bg-emerald-600",
  },
  degraded: {
    chip: "bg-amber-50 text-amber-900 ring-amber-200",
    dot: "bg-amber-500",
  },
  unavailable: {
    chip: "bg-red-50 text-red-800 ring-red-200",
    dot: "bg-red-600",
  },
  "not-configured": {
    chip: "bg-slate-100 text-slate-700 ring-slate-300",
    dot: "bg-slate-400",
  },
  unknown: {
    chip: "bg-slate-50 text-slate-600 ring-slate-200",
    dot: "bg-slate-300",
  },
  external: {
    chip: "bg-sky-50 text-sky-800 ring-sky-200",
    dot: "bg-sky-600",
  },
};

interface StatusBadgeProps {
  status: ServiceStatus | string | undefined;
  /** Optional prefix such as "Status". */
  srPrefix?: string;
  size?: "sm" | "md";
}

export function StatusBadge({ status, srPrefix = "Status", size = "md" }: StatusBadgeProps) {
  const resolved = normalizeStatus(status);
  const styles = STATUS_STYLES[resolved];
  const sizeClass = size === "sm" ? "text-[11px] px-2 py-0.5 gap-1.5" : "text-xs px-2.5 py-1 gap-2";

  return (
    <span
      className={`inline-flex items-center rounded-full font-medium ring-1 ring-inset whitespace-nowrap ${styles.chip} ${sizeClass}`}
    >
      <span className={`h-2 w-2 shrink-0 rounded-full ${styles.dot}`} aria-hidden="true" />
      <span className="sr-only">{srPrefix}: </span>
      {STATUS_LABELS[resolved]}
    </span>
  );
}
