// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { useState } from "react";
import { formatTimestamp } from "../format";
import type { FrameResult } from "../types/demo";

type FrameJsonSectionProps = {
  frames: FrameResult[];
};

/** Per-frame browser over the search-index rows the pipeline wrote. */
export default function FrameJsonSection({ frames }: FrameJsonSectionProps) {
  const withRecord = frames.filter((frame) => frame.record !== undefined);
  const [selectedId, setSelectedId] = useState<string | null>(null);

  const selected = withRecord.find((frame) => frame.id === selectedId) ?? withRecord[0];

  if (withRecord.length === 0) {
    return (
      <section className="p-3">
        <p className="rounded-md border border-dashed border-slate-200 px-3 py-6 text-center text-sm text-slate-400">
          No curation JSON yet. Run a query that samples frames to populate this view.
        </p>
      </section>
    );
  }

  return (
    <section className="flex h-full min-h-0 flex-col p-3">
      <p className="text-sm text-slate-500">Merged per-frame records from the latest run.</p>

      <div className="mt-2 flex min-h-0 flex-1 gap-3">
        <ul className="w-40 shrink-0 space-y-1 overflow-y-auto pr-1">
          {withRecord.map((frame) => {
            const isActive = selected?.id === frame.id;
            return (
              <li key={frame.id}>
                <button
                  type="button"
                  onClick={() => setSelectedId(frame.id)}
                  className={`w-full rounded border px-2 py-1 text-left text-xs ${
                    isActive
                      ? "border-slate-900 bg-slate-900 text-white"
                      : "border-slate-200 text-slate-600 hover:bg-slate-50"
                  }`}
                >
                  <span className="block font-medium">{formatTimestamp(frame.timestamp)}</span>
                  <span
                    className={`block truncate font-mono text-[10px] ${isActive ? "text-slate-300" : "text-slate-400"}`}
                  >
                    {frame.id.slice(0, 10)}
                  </span>
                </button>
              </li>
            );
          })}
        </ul>

        <div className="min-w-0 flex-1 overflow-auto rounded border border-slate-200 bg-slate-50">
          <pre className="p-2 text-[11px] leading-relaxed break-words whitespace-pre-wrap text-slate-700">
            {JSON.stringify(selected?.record, null, 2)}
          </pre>
        </div>
      </div>
    </section>
  );
}
