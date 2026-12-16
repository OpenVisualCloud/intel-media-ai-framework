// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

export type SplitThinking = {
  reasoning: string | null;
  answer: string;
};

const CLOSING_MARKER = "</think>";

/**
 * Splits a raw model reply into its reasoning trace and its final answer.
 * Handles literal and HTML-escaped think tags, and tolerates a missing
 * opening tag. Text without a closing marker is returned unchanged as the
 * answer so no content is ever hidden.
 */
export function splitThinkingContent(rawText: string): SplitThinking {
  const decodedText = rawText.replaceAll("&lt;think&gt;", "<think>").replaceAll("&lt;/think&gt;", CLOSING_MARKER);

  const markerIndex = decodedText.indexOf(CLOSING_MARKER);

  if (markerIndex === -1) {
    return {
      reasoning: null,
      answer: decodedText.replaceAll("<think>", "").trim(),
    };
  }

  const reasoning = decodedText.slice(0, markerIndex).replaceAll("<think>", "").trim();

  const answer = decodedText
    .slice(markerIndex + CLOSING_MARKER.length)
    .replaceAll("<think>", "")
    .replaceAll(CLOSING_MARKER, "")
    .trim();

  return {
    reasoning: reasoning || null,
    answer,
  };
}
