// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import type { FrameResult } from "../types/demo";

type FramePayload = {
  id: string;
  file: string;
  timestamp: number | null;
  sizeBytes: number | null;
  caption: string | null;
  detectionLabels: string[];
  run: string;
  record: unknown;
};

export type FramesSnapshot = {
  frames: FrameResult[];
  /** Curation jobs that indexed the frames. */
  runs: string[];
  /** "run" when scoped to the current query, "latest" when falling back. */
  scope: "run" | "latest" | "none";
};

/**
 * Reads the frames the curation pipeline indexed. `since` is the moment the
 * query was sent; the server uses it to pick the frames indexed by that run,
 * else falls back to the latest curation job. See vite-demo-server.ts.
 */
export async function fetchFrames(since?: number | null, options?: { signal?: AbortSignal }): Promise<FramesSnapshot> {
  const query = since ? `?since=${since}` : "";
  const response = await fetch(`/frames/list${query}`, {
    signal: options?.signal,
  });
  const payload: unknown = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = (payload as { error?: unknown } | null)?.error;
    throw new Error(typeof detail === "string" ? detail : `Frame listing failed (${response.status}).`);
  }

  if (typeof payload !== "object" || payload === null) {
    return { frames: [], runs: [], scope: "none" };
  }

  const body = payload as { frames?: unknown; runs?: unknown; scope?: unknown };
  const frames = Array.isArray(body.frames) ? (body.frames as FramePayload[]) : [];

  return {
    frames: frames.map((frame) => ({
      id: frame.id,
      imageUrl: `/frames/img/${encodeURIComponent(frame.file)}`,
      timestamp: frame.timestamp ?? undefined,
      sizeBytes: frame.sizeBytes ?? undefined,
      caption: frame.caption ?? undefined,
      entities: frame.detectionLabels?.length ? frame.detectionLabels : undefined,
      run: frame.run,
      record: frame.record,
    })),
    runs: Array.isArray(body.runs) ? (body.runs as string[]) : [],
    scope: body.scope === "run" || body.scope === "latest" ? body.scope : "none",
  };
}
