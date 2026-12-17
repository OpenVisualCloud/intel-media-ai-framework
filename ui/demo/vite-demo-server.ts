// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { randomUUID } from "node:crypto";
import { createReadStream, createWriteStream } from "node:fs";
import { open, readdir, rename, stat, unlink } from "node:fs/promises";
import type { IncomingMessage, ServerResponse } from "node:http";
import { basename, join, resolve } from "node:path";
import { pipeline } from "node:stream/promises";
import pg from "pg";
import type { Connect, Plugin } from "vite";

/**
 * The demo's server side, mounted on both `vite` (development) and
 * `vite preview` (the container), so the two behave the same.
 *
 * Frames come from the search index the curation pipeline writes to: one
 * `fusion_chunk` row of type `video_frame` per sampled frame, labelled with the
 * curation job that wrote it. The image itself is a workspace artifact,
 * `workspace://artifacts/frames/<artifact_id>.jpg`, read from the media
 * workspace mounted read-only (except `inputs/`, which takes uploads). The
 * artifact store is media-processing's: the demo reads it and never writes it.
 *
 *   GET /frames/list[?since=<epoch_ms>]  -> frames written since then, else the latest job's
 *   GET /frames/img/<artifact_id>.jpg    -> the JPEG itself
 *   GET /video/info                      -> metadata for the input video
 *   GET /video/file                      -> the video stream, range-capable
 *   POST /video/upload?name=<file>.mp4   -> raw MP4 body, saved to inputs/ (becomes the input video)
 *   POST /reset[?video=1]                -> clears the tenant's search index (and the input videos)
 *   GET /models                          -> every model LiteLLM serves, with its mode
 */
export type DemoServerOptions = {
  /** Host path of the media-processing workspace (inputs/ and artifacts/). */
  workspaceDir: string;
  /** The tenant the MCP servers index under (MEDIA_MCP_TENANT_ID). */
  tenant: string;
  database: pg.PoolConfig;
  liteLlmUrl: string;
  liteLlmApiKey: string;
  /** video-curation-search's MCP endpoint; Reset All calls its clear_index tool. */
  searchMcpUrl: string;
};

export function demoServerPlugin(options: DemoServerOptions): Plugin {
  const framesDir = resolve(options.workspaceDir, "artifacts/frames");
  const inputsDir = resolve(options.workspaceDir, "inputs");
  let pool: pg.Pool | null = null;
  // Created on first use, so the UI still starts when Postgres is down.
  const db = () =>
    (pool ??= new pg.Pool({
      ...options.database,
      max: 4,
      connectionTimeoutMillis: 5000,
      statement_timeout: 10000,
      // The demo only reads; the database refuses any write it might attempt.
      options: "-c default_transaction_read_only=on",
    }));

  const mount = (middlewares: Connect.Server) => {
    middlewares.use("/frames/list", (request, response) => {
      const url = new URL(request.url ?? "/", "http://localhost");
      const since = parseSince(url.searchParams.get("since"));
      void listFrames(db(), options.tenant, since)
        .then((body) => sendJson(response, 200, body))
        .catch((error: unknown) =>
          sendJson(response, 503, {
            error: `Cannot read frames from Postgres: ${message(error)}`,
            frames: [],
            runs: [],
          }),
        );
    });

    middlewares.use("/frames/img", (request, response) => {
      // Only a bare artifact file name is accepted, so the request cannot
      // escape the frames directory.
      const name = (request.url ?? "").split("?")[0].replace(/^\//, "");
      if (!FRAME_FILE.test(name)) {
        response.statusCode = 400;
        response.end("Invalid frame name");
        return;
      }
      response.setHeader("Content-Type", "image/jpeg");
      response.setHeader("Cache-Control", "private, max-age=86400, immutable");
      createReadStream(join(framesDir, name))
        .on("error", () => {
          response.statusCode = 404;
          response.end("Frame not found");
        })
        .pipe(response);
    });

    middlewares.use("/video/info", (_request, response) => {
      void findInputVideo(inputsDir)
        .then((video) =>
          sendJson(
            response,
            200,
            video
              ? { name: video.name, sizeBytes: video.sizeBytes, url: `/video/file?v=${video.modifiedAt}` }
              : { name: null, sizeBytes: null, url: null },
          ),
        )
        .catch((error: unknown) => sendJson(response, 500, { error: message(error) }));
    });

    middlewares.use("/video/file", (request, response) => {
      void findInputVideo(inputsDir)
        .then((video) => {
          if (!video) {
            response.statusCode = 404;
            response.end("No input video");
            return;
          }
          sendVideo(request, response, video);
        })
        .catch(() => {
          response.statusCode = 500;
          response.end("Failed to read input video");
        });
    });

    middlewares.use("/video/upload", (request, response) => {
      if (request.method !== "POST") {
        response.statusCode = 405;
        response.end("Use POST");
        return;
      }
      void saveUpload(request, inputsDir)
        .then((name) => sendJson(response, 201, { name }))
        .catch((error: unknown) =>
          sendJson(response, error instanceof UploadError ? 400 : 500, { error: message(error) }),
        );
    });

    middlewares.use("/reset", (request, response) => {
      if (request.method !== "POST") {
        response.statusCode = 405;
        response.end("Use POST");
        return;
      }
      const withVideo = new URL(request.url ?? "/", "http://localhost").searchParams.get("video") === "1";
      void resetAll(options.searchMcpUrl, options.tenant, withVideo ? inputsDir : null)
        .then((body) => sendJson(response, 200, body))
        .catch((error: unknown) => sendJson(response, 502, { error: `Reset failed: ${message(error)}` }));
    });

    middlewares.use("/models", (_request, response) => {
      void listModels(options.liteLlmUrl, options.liteLlmApiKey)
        .then((models) => sendJson(response, 200, { models }))
        .catch((error: unknown) =>
          sendJson(response, 502, {
            error: `Cannot read models from LiteLLM: ${message(error)}`,
            models: [],
          }),
        );
    });
  };

  return {
    name: "imf-demo-server",
    configureServer: (server) => mount(server.middlewares),
    configurePreviewServer: (server) => mount(server.middlewares),
  };
}

const FRAME_FILE = /^[0-9a-f]{64}\.jpg$/;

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

type FrameRow = {
  chunk_id: string;
  job_id: string | null;
  start_ns: string;
  end_ns: string;
  fused_text: string;
  labels: string[];
  frame: { uri?: string; size_bytes?: number } | null;
  artifact_refs: unknown;
  tool_contracts: unknown;
  updated_at: Date;
};

const FRAMES_SQL = `
  SELECT fc.chunk_id, fc.job_id, lower(fc.time_span) AS start_ns, upper(fc.time_span) AS end_ns,
         fc.fused_text, fc.artifact_refs, fc.tool_contracts, fc.updated_at,
         (SELECT r FROM jsonb_array_elements(fc.artifact_refs) r
           WHERE r->>'kind' = 'frame' LIMIT 1) AS frame,
         ARRAY(SELECT DISTINCT d.label FROM detection d
                WHERE d.tenant = fc.tenant AND d.chunk_id = fc.chunk_id) AS labels
    FROM fusion_chunk fc
   WHERE fc.tenant = $1 AND fc.source_type = 'video_frame' AND %WHERE%
   ORDER BY lower(fc.time_span)
   LIMIT 1000`;

/**
 * Frames indexed since the query was sent, which is what the current run
 * produced. Before the first one lands (or with no run), the latest curation
 * job's frames are shown instead.
 */
async function listFrames(
  db: pg.Pool,
  tenant: string,
  since: number | null,
): Promise<{ frames: FramePayload[]; runs: string[]; scope: "run" | "latest" | "none" }> {
  if (since !== null) {
    // shortcut: compares the browser's clock with Postgres's; fine while both run on one host.
    const { rows } = await db.query<FrameRow>(
      FRAMES_SQL.replace("%WHERE%", "fc.updated_at >= to_timestamp($2::double precision / 1000)"),
      [tenant, since],
    );
    if (rows.length > 0) return toPayload(rows, "run");
  }

  const { rows } = await db.query<FrameRow>(
    FRAMES_SQL.replace(
      "%WHERE%",
      `fc.job_id IS NOT DISTINCT FROM (
         SELECT job_id FROM fusion_chunk
          WHERE tenant = $1 AND source_type = 'video_frame'
          ORDER BY updated_at DESC LIMIT 1)`,
    ),
    [tenant],
  );
  return toPayload(rows, rows.length > 0 ? "latest" : "none");
}

function toPayload(rows: FrameRow[], scope: "run" | "latest" | "none") {
  const frames = rows.flatMap((row): FramePayload[] => {
    const file = basename(row.frame?.uri ?? "");
    if (!FRAME_FILE.test(file)) return [];
    return [
      {
        id: String(row.chunk_id),
        file,
        timestamp: Number(row.start_ns) / 1e9,
        sizeBytes: row.frame?.size_bytes ?? null,
        caption: row.fused_text,
        detectionLabels: row.labels,
        run: row.job_id ?? "",
        record: {
          chunk_id: Number(row.chunk_id),
          job_id: row.job_id,
          start_ns: Number(row.start_ns),
          end_ns: Number(row.end_ns),
          fused_text: row.fused_text,
          detections: row.labels,
          artifact_refs: row.artifact_refs,
          tool_contracts: row.tool_contracts,
          indexed_at: row.updated_at,
        },
      },
    ];
  });
  const runs = [...new Set(frames.map((frame) => frame.run).filter(Boolean))];
  return { frames, runs, scope };
}

/** Every model LiteLLM serves, deduplicated, with its mode (chat, embedding, ...). */
async function listModels(baseUrl: string, apiKey: string): Promise<{ name: string; mode: string | null }[]> {
  const response = await fetch(`${baseUrl.replace(/\/+$/, "")}/v1/model/info`, {
    headers: { Authorization: `Bearer ${apiKey}` },
    signal: AbortSignal.timeout(10000),
  });
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  const body = (await response.json()) as {
    data?: { model_name?: string; model_info?: { mode?: string | null } }[];
  };
  const models = new Map<string, string | null>();
  for (const entry of body.data ?? []) {
    if (entry.model_name && !models.get(entry.model_name)) {
      models.set(entry.model_name, entry.model_info?.mode ?? null);
    }
  }
  return [...models].map(([name, mode]) => ({ name, mode })).sort((a, b) => a.name.localeCompare(b.name));
}

type InputVideo = { path: string; name: string; sizeBytes: number; modifiedAt: number };

/** The newest MP4 in the workspace inputs folder. */
async function findInputVideo(inputsDir: string): Promise<InputVideo | null> {
  let entries;
  try {
    entries = await readdir(inputsDir, { withFileTypes: true });
  } catch {
    return null;
  }

  const videos = await Promise.all(
    entries
      .filter((entry) => entry.isFile() && entry.name.toLowerCase().endsWith(".mp4"))
      .map(async (entry) => {
        const path = join(inputsDir, entry.name);
        const info = await stat(path).catch(() => null);
        if (!info) return null;
        return { path, name: entry.name, sizeBytes: info.size, modifiedAt: info.mtimeMs };
      }),
  );

  const found = videos
    .filter((video): video is InputVideo => video !== null)
    .sort((a, b) => b.modifiedAt - a.modifiedAt);
  return found[0] ?? null;
}

/**
 * Streams the video, honouring a Range request so the player can seek without
 * downloading the whole file first.
 */
function sendVideo(request: IncomingMessage, response: ServerResponse, video: InputVideo): void {
  const total = video.sizeBytes;
  const range = parseRange(request.headers.range, total);

  response.setHeader("Content-Type", "video/mp4");
  response.setHeader("Accept-Ranges", "bytes");

  // An unsatisfiable range must not fall back to sending the whole file.
  if (range === "unsatisfiable") {
    response.statusCode = 416;
    response.setHeader("Content-Range", `bytes */${total}`);
    response.end();
    return;
  }

  if (!range) {
    response.setHeader("Content-Length", total);
    createReadStream(video.path).pipe(response);
    return;
  }

  response.statusCode = 206;
  response.setHeader("Content-Range", `bytes ${range.start}-${range.end}/${total}`);
  response.setHeader("Content-Length", range.end - range.start + 1);
  createReadStream(video.path, { start: range.start, end: range.end }).pipe(response);
}

/** `bytes=<start>-<end>`, where the end is optional. */
function parseRange(
  header: string | undefined,
  total: number,
): { start: number; end: number } | "unsatisfiable" | null {
  const match = /^bytes=(\d*)-(\d*)$/.exec(header ?? "");
  if (!match) return null;

  const [, rawStart, rawEnd] = match;
  let start = rawStart ? Number(rawStart) : 0;
  let end = rawEnd ? Number(rawEnd) : total - 1;

  // A suffix range (`bytes=-500`) asks for the last N bytes.
  if (!rawStart && rawEnd) {
    start = Math.max(0, total - Number(rawEnd));
    end = total - 1;
  }

  if (start >= total) return "unsatisfiable";
  end = Math.min(end, total - 1);
  if (start > end || start < 0) return "unsatisfiable";
  return { start, end };
}

// A bare file name only, so the upload cannot escape inputs/.
const UPLOAD_NAME = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.mp4$/i;
const MAX_UPLOAD_BYTES = 2 * 1024 ** 3;

class UploadError extends Error {}

/**
 * Streams the request body to a hidden temp file in inputs/, checks it is an
 * MP4 (`ftyp` box) within the size cap, then renames it into place and
 * deletes every other MP4 there.
 */
async function saveUpload(request: IncomingMessage, inputsDir: string): Promise<string> {
  const name = new URL(request.url ?? "/", "http://localhost").searchParams.get("name") ?? "";
  if (!UPLOAD_NAME.test(name)) throw new UploadError("Name must be a plain <name>.mp4 (letters, digits, . _ -)");
  if (Number(request.headers["content-length"] ?? 0) > MAX_UPLOAD_BYTES) throw new UploadError("File exceeds 2 GiB");

  const temp = join(inputsDir, `.upload-${randomUUID()}.part`);
  try {
    let size = 0;
    request.on("data", (chunk: Buffer) => {
      size += chunk.length;
      if (size > MAX_UPLOAD_BYTES) request.destroy(new UploadError("File exceeds 2 GiB"));
    });
    await pipeline(request, createWriteStream(temp, { flags: "wx", mode: 0o644 }));

    const header = Buffer.alloc(8);
    const file = await open(temp, "r");
    await file.read(header, 0, 8, 0).finally(() => file.close());
    if (header.toString("latin1", 4, 8) !== "ftyp") throw new UploadError("Not an MP4 file");

    await rename(temp, join(inputsDir, name));
    // The flow curates every MP4 in inputs/, so the upload must be the only one.
    for (const entry of await readdir(inputsDir, { withFileTypes: true })) {
      if (entry.isFile() && entry.name !== name && entry.name.toLowerCase().endsWith(".mp4")) {
        await unlink(join(inputsDir, entry.name)).catch(() => undefined);
      }
    }
    return name;
  } catch (error) {
    await unlink(temp).catch(() => undefined);
    throw error;
  }
}

/**
 * Reset All clears what the demo owns: the tenant's search index, through the search server's own clear_index (the
 * demo's database session is read-only), and, if asked, the uploaded videos. The frame JPEGs stay: they belong to
 * media-processing's artifact store, whose provenance records describe them, and with the index cleared no view
 * lists them any more.
 */
async function resetAll(mcpUrl: string, tenant: string, inputsDir: string | null) {
  const cleared = await callMcpTool(mcpUrl, "clear_index", { tenant, confirm_tenant: tenant });
  const deleteMatching = async (dir: string, keep: (name: string) => boolean) => {
    let count = 0;
    for (const entry of await readdir(dir, { withFileTypes: true }).catch(() => [])) {
      if (entry.isFile() && keep(entry.name)) {
        await unlink(join(dir, entry.name));
        count += 1;
      }
    }
    return count;
  };
  const deletedVideos = inputsDir ? await deleteMatching(inputsDir, (name) => name.toLowerCase().endsWith(".mp4")) : 0;
  return { cleared, deletedVideos };
}

type JsonRpcReply = {
  result?: { isError?: boolean; content?: { text?: string }[]; structuredContent?: unknown };
  error?: { message?: string };
};

/** One MCP tool call over streamable HTTP: initialize, then tools/call in that session. */
async function callMcpTool(url: string, name: string, args: Record<string, unknown>): Promise<unknown> {
  let session: string | null = null;
  const post = async (body: object): Promise<JsonRpcReply | null> => {
    const response = await fetch(url, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "application/json, text/event-stream",
        ...(session ? { "mcp-session-id": session } : {}),
      },
      body: JSON.stringify({ jsonrpc: "2.0", ...body }),
      signal: AbortSignal.timeout(60000),
    });
    if (!response.ok) throw new Error(`search MCP HTTP ${response.status}`);
    session ??= response.headers.get("mcp-session-id");
    const text = await response.text();
    // An SSE reply carries the JSON-RPC message on its data: line.
    const json = text.trimStart().startsWith("{") ? text : (/^data: (.*)$/m.exec(text)?.[1] ?? "");
    return json ? (JSON.parse(json) as JsonRpcReply) : null;
  };

  await post({
    id: 1,
    method: "initialize",
    params: { protocolVersion: "2025-06-18", capabilities: {}, clientInfo: { name: "imf-demo-ui", version: "1" } },
  });
  await post({ method: "notifications/initialized" });
  const reply = await post({ id: 2, method: "tools/call", params: { name, arguments: args } });
  if (reply?.error) throw new Error(reply.error.message ?? "MCP error");
  if (reply?.result?.isError) throw new Error(reply.result.content?.[0]?.text ?? "tool error");
  return reply?.result?.structuredContent ?? null;
}

/** A run older than this is stale, whatever the client claims. */
const MAX_RUN_AGE_MS = 12 * 60 * 60 * 1000;

/**
 * Validates the run-start timestamp supplied by the UI. Anything implausible
 * is dropped in favour of the latest job's frames.
 */
function parseSince(raw: string | null): number | null {
  const value = Number(raw);
  if (!Number.isFinite(value) || value <= 0) return null;
  const now = Date.now();
  if (value > now + 60_000 || value < now - MAX_RUN_AGE_MS) return null;
  return value;
}

function sendJson(response: ServerResponse, status: number, body: unknown): void {
  response.statusCode = status;
  response.setHeader("Content-Type", "application/json");
  response.setHeader("Cache-Control", "no-store");
  response.end(JSON.stringify(body));
}

function message(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}
