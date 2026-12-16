// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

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

/**
 * Uploads an MP4 to the workspace inputs folder; the newest one becomes the
 * input video. XHR, not fetch: only XHR reports upload progress.
 */
export function uploadVideo(file: File, onProgress: (fraction: number) => void): Promise<void> {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open("POST", `/video/upload?name=${encodeURIComponent(file.name)}`);
    request.setRequestHeader("Content-Type", "video/mp4");
    request.upload.onprogress = (event) => {
      if (event.lengthComputable) onProgress(event.loaded / event.total);
    };
    request.onload = () => {
      if (request.status >= 200 && request.status < 300) return resolve();
      let error = `Upload failed (${request.status})`;
      try {
        error = (JSON.parse(request.responseText) as { error?: string }).error ?? error;
      } catch {
        // Non-JSON body: keep the status message.
      }
      reject(new Error(error));
    };
    request.onerror = () => reject(new Error("Upload failed: network error"));
    request.send(file);
  });
}

/** Clears the tenant's search index and frame JPEGs, and the input videos if asked. */
export async function resetAll(deleteVideo: boolean): Promise<void> {
  const response = await fetch(`/reset${deleteVideo ? "?video=1" : ""}`, { method: "POST" });
  if (!response.ok) {
    const payload = (await response.json().catch(() => ({}))) as { error?: string };
    throw new Error(payload.error ?? `Reset failed (${response.status})`);
  }
}
