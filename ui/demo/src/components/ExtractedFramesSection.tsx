// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { formatFileSize, formatTimestamp } from "../format";
import type { FrameResult } from "../types/demo";

type ExtractedFramesSectionProps = {
  frames: FrameResult[];
  error?: string | null;
  isPolling?: boolean;
  runs?: string[];
  scope?: "run" | "latest" | "none";
  onRefresh?: () => void;
};

export default function ExtractedFramesSection({
  frames,
  error,
  isPolling,
  runs = [],
  scope = "none",
  onRefresh,
}: ExtractedFramesSectionProps) {
  return (
    <section className="p-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="min-w-0">
          <p className="text-sm text-slate-500">
            {frames.length > 0
              ? `${frames.length} frame${frames.length === 1 ? "" : "s"} ${
                  scope === "run" ? "from this run." : "from the most recent curation job."
                }`
              : "Frames sampled by the Intel Media AI Framework video-curation flow."}
          </p>
          {runs.length > 0 && (
            <p className="truncate font-mono text-[11px] text-slate-400" title={runs.join(", ")}>
              {runs.join(", ")}
            </p>
          )}
        </div>

        <div className="flex items-center gap-2 text-xs text-slate-400">
          {isPolling && <span>Watching for new frames…</span>}
          {onRefresh && (
            <button
              type="button"
              onClick={onRefresh}
              className="rounded border border-slate-300 px-2 py-0.5 font-medium text-slate-600 hover:bg-slate-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-slate-900"
            >
              Refresh
            </button>
          )}
        </div>
      </div>

      {error && (
        <p className="mt-2 rounded border border-amber-200 bg-amber-50 px-2 py-1.5 text-xs text-amber-700">
          Could not read frames. {error}
        </p>
      )}

      {frames.length === 0 ? (
        <p className="mt-3 rounded-md border border-dashed border-slate-200 px-3 py-6 text-center text-sm text-slate-400">
          No frames yet. Run a curation query to sample frames from the video.
        </p>
      ) : (
        <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-3">
          {frames.map((frame) => (
            <article key={frame.id} className="min-w-0 rounded-md border border-slate-200 p-2">
              <div className="flex aspect-video w-full items-center justify-center overflow-hidden rounded bg-slate-100 text-xs text-slate-400">
                {frame.imageUrl ? (
                  <img
                    src={frame.imageUrl}
                    alt={frame.caption ?? `Frame at ${formatTimestamp(frame.timestamp)}`}
                    loading="lazy"
                    className="h-full w-full object-cover"
                  />
                ) : (
                  "Frame Preview"
                )}
              </div>

              <div className="mt-2 flex items-baseline justify-between gap-2">
                <p className="text-xs font-medium text-slate-600">
                  {frame.timestamp === undefined ? "Unknown time" : formatTimestamp(frame.timestamp)}
                </p>
                {frame.sizeBytes !== undefined && (
                  <p className="text-xs text-slate-400">{formatFileSize(frame.sizeBytes)}</p>
                )}
              </div>

              {frame.caption && <p className="mt-1 line-clamp-3 text-sm text-slate-500">{frame.caption}</p>}

              {frame.entities && frame.entities.length > 0 && (
                <div className="mt-1 flex flex-wrap gap-1">
                  {frame.entities.map((entity) => (
                    <span
                      key={entity}
                      className="rounded-full border border-slate-200 bg-slate-50 px-1.5 py-0.5 text-[10px] font-medium text-slate-600"
                    >
                      {entity}
                    </span>
                  ))}
                </div>
              )}

              <p className="mt-1 truncate font-mono text-[11px] text-slate-400" title={frame.id}>
                {frame.id.slice(0, 12)}
              </p>
            </article>
          ))}
        </div>
      )}
    </section>
  );
}
