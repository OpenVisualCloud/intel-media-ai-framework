// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { useState } from "react";
import { formatTimestamp } from "../format";
import type { SearchResult } from "../types/demo";

const TABS = ["Response", "Search Results"] as const;
type Tab = (typeof TABS)[number];

type ResultsSectionProps = {
  response: string;
  searchResults: SearchResult[];
  /** Set when a search ran but its hits could not be read back. */
  searchError?: string | null;
  canJumpToVideo: boolean;
  onJumpToTimestamp: (timestamp: number) => void;
};

export default function ResultsSection({
  response,
  searchResults,
  searchError,
  canJumpToVideo,
  onJumpToTimestamp,
}: ResultsSectionProps) {
  const [activeTab, setActiveTab] = useState<Tab>("Response");

  return (
    <section className="p-3">
      <p className="text-sm text-slate-500">Curation and search output for this session.</p>

      <div className="mt-3 flex flex-wrap gap-1.5" role="tablist">
        {TABS.map((tab) => (
          <button
            key={tab}
            type="button"
            role="tab"
            aria-selected={activeTab === tab}
            onClick={() => setActiveTab(tab)}
            className={`rounded-md border px-3 py-1.5 text-sm font-medium focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-slate-900 ${
              activeTab === tab
                ? "border-slate-900 bg-slate-900 text-white"
                : "border-slate-300 bg-white text-slate-700 hover:bg-slate-50"
            }`}
          >
            {tab}
          </button>
        ))}
      </div>

      <div className="mt-3 rounded-md border border-slate-200 bg-slate-50/60 p-3">
        {activeTab === "Response" && (
          <p className="text-sm whitespace-pre-wrap text-slate-800">
            {response || <span className="text-slate-400">The LangFlow response will appear here.</span>}
          </p>
        )}

        {activeTab === "Search Results" && (
          <>
            {searchResults.length === 0 ? (
              searchError ? (
                // A search that ran and a search that was never asked for must
                // not look alike: the first is a fault, the second is idle.
                <div role="status" className="rounded-md border border-amber-300 bg-amber-50 p-3">
                  <p className="text-sm font-medium text-amber-900">Search results could not be read.</p>
                  <p className="mt-1 text-sm text-amber-800">{searchError}</p>
                  <p className="mt-1 text-xs text-amber-700">
                    The query itself succeeded — see the Response tab. Check the Execution tab for the tool calls this
                    run made.
                  </p>
                </div>
              ) : (
                <p className="text-sm text-slate-400">Ask for a scene and the matching frames will appear here.</p>
              )
            ) : (
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                {searchResults.map((result) => (
                  <article
                    key={result.id}
                    className="flex min-w-0 flex-col rounded-md border border-slate-200 bg-white p-2"
                  >
                    <div className="flex aspect-video w-full items-center justify-center rounded bg-slate-100 text-xs text-slate-400">
                      {result.imageUrl ? (
                        <img src={result.imageUrl} alt={result.text} className="h-full w-full rounded object-cover" />
                      ) : (
                        "No frame image"
                      )}
                    </div>

                    <div className="mt-2 flex flex-wrap items-center gap-x-2 gap-y-1">
                      <p className="text-xs font-medium text-slate-600">
                        {result.timestamp === undefined ? "Unknown time" : formatTimestamp(result.timestamp)}
                      </p>
                    </div>

                    <div className="mt-1 flex flex-wrap gap-1">
                      <Score label="Rerank" value={result.rerankScore} strong />
                      <Score
                        label="Retrieval"
                        value={result.retrievalScore}
                        title="Hybrid retrieval score (rank fusion); only meaningful relative to other hits"
                      />
                    </div>

                    <p className="mt-2 text-sm text-slate-600">{result.text}</p>

                    {result.transcript && (
                      <p className="mt-1 text-xs text-slate-500 italic">Audio: {result.transcript}</p>
                    )}

                    {result.caption && result.labels?.length ? (
                      <div className="mt-1 flex flex-wrap gap-1">
                        {result.labels.map((label) => (
                          <span key={label} className="rounded bg-slate-100 px-1.5 py-0.5 text-xs text-slate-600">
                            {label}
                          </span>
                        ))}
                      </div>
                    ) : null}

                    <button
                      type="button"
                      disabled={!canJumpToVideo || result.timestamp === undefined}
                      onClick={() => onJumpToTimestamp(result.timestamp ?? 0)}
                      className="mt-2 self-start rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-slate-900 disabled:cursor-not-allowed disabled:text-slate-400"
                    >
                      Jump to video
                    </button>
                  </article>
                ))}
              </div>
            )}
          </>
        )}
      </div>
    </section>
  );
}

/**
 * A raw retrieval score, omitted when the tool sent none.
 *
 * Shown as the plain 0-1 value the model returned rather than a percentage:
 * these are uncalibrated scores, so "59.7%" invited the reading that a frame was
 * 59.7% relevant, which is not what either number means.
 */
function Score({
  label,
  value,
  strong = false,
  title = `${label} score, 0-1 (higher is a closer match)`,
}: {
  label: string;
  value: number | undefined;
  strong?: boolean;
  title?: string;
}) {
  if (value === undefined) return null;
  return (
    <span
      title={title}
      className={`rounded px-1.5 py-0.5 text-xs font-medium tabular-nums ${
        strong ? "bg-slate-900 text-white" : "bg-slate-100 text-slate-600"
      }`}
    >
      {label} {value.toFixed(3)}
    </span>
  );
}
