// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { isRecord, isToolInvocation, numberOf, stringOf, walkPayload } from "./payload";
import type { SearchResult } from "../types/demo";

/**
 * Recovers the hits produced by the video-curation-search `search` tool.
 *
 * Hits are found by shape -- entries carrying a caption plus a score -- rather
 * than at a known path, because where a tool's output surfaces depends on how
 * the flow is wired. See `payload.ts`.
 *
 * A frame hit's `chunk_id` is `frame:<artifact_id>`, and the artifact id names
 * the frame image in the workspace, so the thumbnail needs no lookup.
 */
export type SearchExtraction = {
  /** Hits recovered from any source, best effort. */
  results: SearchResult[];
  /**
   * Whether this run shows any sign of having searched. False leaves whatever
   * the panel already shows in place, because a curate-only or status-only
   * run is not evidence that the previous hits are stale.
   */
  searched: boolean;
  /**
   * Set when a search ran but no hits could be decoded from any source, or
   * when the only source that could have carried them was unavailable.
   * Surfaced in the panel: a broken extractor and an unasked question must not
   * look alike.
   */
  problem?: string;
};

export function extractSearchResults(sources: unknown[]): SearchExtraction {
  const scan = scanForHits(sources);

  if (scan.hits.length === 0) {
    if (!scan.sawSearchTool) return { results: [], searched: false };
    return {
      results: [],
      searched: true,
      problem:
        "A search ran, but its results could not be read from the LangFlow " + "response or the execution trace.",
    };
  }

  // Several tool calls in one run can return the same chunk.
  const results = new Map<string, SearchResult>();
  for (const hit of scan.hits) {
    const existing = results.get(hit.id);
    if (!existing || (hit.rerankScore ?? 0) > (existing.rerankScore ?? 0)) {
      results.set(hit.id, hit);
    }
  }

  return {
    results: [...results.values()].sort((a, b) => (b.rerankScore ?? 0) - (a.rerankScore ?? 0)),
    searched: true,
  };
}

// ---------------------------------------------------------------------------
// Source scanning
// ---------------------------------------------------------------------------

/** Fields that may carry the indexed document of a hit. */
const DOCUMENT_KEYS = ["fused_caption", "content", "page_content", "document"];
/** Fields that mark a record as retrieved rather than merely textual. */
const SCORE_KEYS = ["rerank_score", "retrieval_score", "score"];
/** Tool names that mean a retrieval ran; diagnostics only, never extraction. */
const RETRIEVAL_TOOL = /search|retriev|query|vector|vdb|rag/i;

type Scan = {
  hits: SearchResult[];
  /** A retrieval tool was invoked, whether or not its output was readable. */
  sawSearchTool: boolean;
};

/** Collects everything across the sources that is shaped like a hit list. */
function scanForHits(sources: unknown[]): Scan {
  const hits: SearchResult[] = [];
  // The same tool output is often visible in two sources at once -- the run
  // payload and the trace -- so identical hits are dropped on sight.
  const signatures = new Set<string>();
  let sawSearchTool = false;

  walkPayload(sources, (value) => {
    if (!Array.isArray(value)) {
      if (isToolInvocation(value, RETRIEVAL_TOOL)) sawSearchTool = true;
      return;
    }

    const found = value.filter(isHitLike);
    // A mixed array is not a result set; requiring the majority avoids
    // mistaking an unrelated list that happens to contain one hit-like item.
    if (found.length === 0 || found.length * 2 < value.length) return;

    for (const raw of found) {
      const hit = toSearchHit(raw);
      if (!hit) continue;
      const signature = signatureOf(hit);
      if (signatures.has(signature)) continue;
      signatures.add(signature);
      hits.push(hit);
    }
  });

  return { hits, sawSearchTool };
}

function signatureOf(hit: SearchResult): string {
  return [hit.id, hit.rerankScore ?? "", hit.retrievalScore ?? ""].join("|");
}

/**
 * A retrieved record: an indexed document plus evidence that it came back from
 * a store rather than being ordinary message text. Deliberately tolerant, since
 * the point is to survive the store or the tool changing its field names.
 */
function isHitLike(value: unknown): boolean {
  if (!isRecord(value) || Array.isArray(value)) return false;

  const hasDocument = DOCUMENT_KEYS.some((key) => typeof value[key] === "string" && (value[key] as string).length > 0);
  if (!hasDocument) return false;

  const scored = SCORE_KEYS.some((key) => typeof value[key] === "number");
  const described = isRecord(value.metadata) && !Array.isArray(value.metadata);
  return scored || described;
}

// ---------------------------------------------------------------------------
// Field mapping
// ---------------------------------------------------------------------------

const FRAME_CHUNK = /^frame:([0-9a-f]{64})$/;

function toSearchHit(raw: unknown): SearchResult | null {
  if (!isRecord(raw) || Array.isArray(raw)) return null;

  const text = DOCUMENT_KEYS.map((key) => raw[key]).find((value): value is string => typeof value === "string");
  if (!text) return null;

  const id = stringOf(raw, ["chunk_id", "content_id", "id"]) ?? `hit-${Math.random().toString(36).slice(2)}`;
  const frame = FRAME_CHUNK.exec(id);
  const startNs = numberOf(raw, ["start_ns"]);
  const spoken = raw.source_type === "transcript_segment";

  return {
    id,
    imageUrl: frame ? `/frames/img/${frame[1]}.jpg` : undefined,
    timestamp: startNs === undefined ? undefined : startNs / 1_000_000_000,
    text,
    caption: spoken ? undefined : text,
    transcript: spoken ? text : undefined,
    retrievalScore: numberOf(raw, ["retrieval_score"]),
    rerankScore: numberOf(raw, ["rerank_score", "score"]),
  };
}
