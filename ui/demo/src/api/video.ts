export type VideoInfo = {
  name: string;
  sizeBytes: number | null;
  url: string;
};

type VideoInfoPayload = {
  name?: string | null;
  sizeBytes?: number | null;
  url?: string | null;
};

/**
 * Metadata for the fixed input video served from the workspace `inputs` folder.
 * Returns null when the folder holds no video, so the panel can say so instead
 * of rendering a broken player.
 */
export async function fetchVideoInfo(): Promise<VideoInfo | null> {
  const response = await fetch("/video/info");
  if (!response.ok) throw new Error(`Video info failed (${response.status})`);

  const payload = (await response.json()) as VideoInfoPayload;
  if (!payload.name || !payload.url) return null;

  return {
    name: payload.name,
    sizeBytes: typeof payload.sizeBytes === "number" ? payload.sizeBytes : null,
    url: payload.url,
  };
}
