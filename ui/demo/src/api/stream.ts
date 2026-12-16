// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

/**
 * Reads a newline-delimited JSON stream and yields each parsed record.
 * LangFlow's streaming run endpoint emits one JSON object per line rather
 * than prefixed `data:` SSE frames.
 */
export async function* readNdjson(body: ReadableStream<Uint8Array>, signal?: AbortSignal): AsyncGenerator<unknown> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  try {
    while (true) {
      if (signal?.aborted) throw new DOMException("Aborted", "AbortError");

      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });

      let newlineIndex = buffer.indexOf("\n");
      while (newlineIndex !== -1) {
        const line = buffer.slice(0, newlineIndex).trim();
        buffer = buffer.slice(newlineIndex + 1);
        const record = parseLine(line);
        if (record !== undefined) yield record;
        newlineIndex = buffer.indexOf("\n");
      }
    }

    const record = parseLine(buffer.trim());
    if (record !== undefined) yield record;
  } finally {
    reader.cancel().catch(() => undefined);
  }
}

function parseLine(line: string): unknown | undefined {
  if (!line) return undefined;
  // Tolerate `data:` prefixes in case the server negotiates classic SSE.
  const payload = line.startsWith("data:") ? line.slice(5).trim() : line;
  if (!payload || payload === "[DONE]") return undefined;

  try {
    return JSON.parse(payload);
  } catch {
    return undefined;
  }
}
