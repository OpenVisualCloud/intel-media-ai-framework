import { createReadStream } from "node:fs";
import { readdir, stat } from "node:fs/promises";
import type { IncomingMessage, ServerResponse } from "node:http";
import { basename, join, resolve } from "node:path";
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
 * workspace mounted read-only.
 *
 *   GET /frames/list[?since=<epoch_ms>]  -> frames written since then, else the latest job's
 *   GET /frames/img/<artifact_id>.jpg    -> the JPEG itself
 *   GET /video/info                      -> metadata for the input video
 *   GET /video/file                      -> the video stream, range-capable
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
              ? { name: video.name, sizeBytes: video.sizeBytes, url: "/video/file" }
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
