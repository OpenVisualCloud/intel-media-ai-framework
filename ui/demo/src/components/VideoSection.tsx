// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { useState } from "react";
import { createPortal } from "react-dom";
import { formatFileSize, formatTimestamp } from "../format";
import { uploadVideo, type VideoInfo } from "../api/video";
import ModelsTable from "./ModelsTable";
import { useUploadLabel } from "./useUploadLabel";

type VideoSectionProps = {
  videoInfo: VideoInfo | null;
  videoError: string | null;
  videoDuration: number | null;
  videoRef: React.RefObject<HTMLVideoElement | null>;
  onDurationLoaded: (duration: number) => void;
  /** An MP4 replacing the current video; the parent confirms, uploads it and resets everything else. */
  onPick: (file: File) => void;
  /** An MP4 uploaded straight away, as there was no video to replace. */
  onUploaded: () => void;
};

/**
 * Plays the input video (the newest MP4 in the workspace `inputs` folder) and
 * uploads a new one, asking first when it replaces one.
 */
export default function VideoSection({
  videoInfo,
  videoError,
  videoDuration,
  videoRef,
  onDurationLoaded,
  onPick,
  onUploaded,
}: VideoSectionProps) {
  const [progress, setProgress] = useState<number | null>(null);
  const uploadLabel = useUploadLabel(progress);
  const [dragging, setDragging] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);

  const upload = (file: File | undefined) => {
    if (!file || progress !== null) return;
    if (!file.name.toLowerCase().endsWith(".mp4")) {
      setUploadError("Only .mp4 files can be uploaded.");
      return;
    }
    setUploadError(null);
    // Unknown (the info request failed) counts as a video present, so it still asks.
    if (videoInfo || videoError) {
      onPick(file);
      return;
    }
    setProgress(0);
    uploadVideo(file, setProgress)
      .then(onUploaded)
      .catch((error: unknown) => setUploadError(error instanceof Error ? error.message : String(error)))
      .finally(() => setProgress(null));
  };

  return (
    <section className="p-3">
      <p className="text-sm text-slate-500">Source video: the newest MP4 in the workspace inputs folder.</p>

      <label
        onDragOver={(event) => {
          event.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(event) => {
          event.preventDefault();
          setDragging(false);
          upload(event.dataTransfer.files[0]);
        }}
        className={`mt-3 flex flex-col items-center justify-center gap-1 rounded-md border-2 border-dashed px-3 py-4 text-center text-sm ${
          progress !== null
            ? "cursor-wait border-slate-300"
            : dragging
              ? "cursor-copy border-blue-500 bg-blue-50"
              : "cursor-pointer border-slate-300 hover:bg-slate-50"
        }`}
      >
        <span className="font-medium text-slate-700">Drop an MP4 here, or click to browse</span>
        <span className="text-xs text-slate-500">
          {videoInfo || videoError
            ? "It replaces the current source video and resets the index and chat (max 2 GiB)"
            : "It becomes the source video (max 2 GiB)"}
        </span>
        <input
          type="file"
          accept="video/mp4"
          className="sr-only"
          disabled={progress !== null}
          onChange={(event) => {
            upload(event.target.files?.[0]);
            event.target.value = "";
          }}
        />
      </label>
      {/* Portal: dockview panels trap `fixed`, so the overlay would only cover this panel. */}
      {progress !== null &&
        createPortal(
          <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/40 p-4">
            <div
              role="dialog"
              aria-modal="true"
              aria-labelledby="upload-title"
              className="w-full max-w-md rounded-lg bg-white p-4 shadow-xl"
            >
              <h2 id="upload-title" className="text-base font-semibold text-slate-900">
                Uploading video
              </h2>
              <progress
                value={progress}
                max={1}
                aria-label="Upload progress"
                className="mt-3 h-2 w-full accent-blue-600"
              />
              <p className="mt-1 h-5 truncate text-sm text-slate-700 tabular-nums">{uploadLabel}</p>
            </div>
          </div>,
          document.body,
        )}
      {uploadError && (
        <p role="alert" className="mt-2 text-sm text-red-700">
          {uploadError}
        </p>
      )}

      {videoError ? (
        <p className="mt-3 rounded-md border border-amber-200 bg-amber-50 px-3 py-2 text-sm text-amber-800">
          {videoError}
        </p>
      ) : !videoInfo ? (
        <p className="mt-3 rounded-md border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-slate-500">
          No MP4 found in the workspace inputs folder.
        </p>
      ) : (
        <div className="mt-3 space-y-2">
          <video
            ref={videoRef}
            src={videoInfo.url}
            controls
            preload="metadata"
            onLoadedMetadata={(event) => onDurationLoaded(event.currentTarget.duration)}
            className="aspect-video max-h-full w-full max-w-full rounded-md bg-black object-contain"
          />

          <dl className="grid grid-cols-1 gap-x-4 gap-y-1.5 text-sm sm:grid-cols-2">
            <MetaItem label="Filename" value={videoInfo.name} />
            <MetaItem label="Duration" value={formatTimestamp(videoDuration)} />
            <MetaItem
              label="File size"
              value={videoInfo.sizeBytes === null ? "—" : formatFileSize(videoInfo.sizeBytes)}
            />
            <MetaItem label="Format" value="video/mp4" />
            <MetaItem label="Status" value="Ready" />
          </dl>
        </div>
      )}

      <div className="mt-4 border-t border-slate-200 pt-3">
        <ModelsTable />
      </div>
    </section>
  );
}

function MetaItem({ label, value }: { label: string; value: string }) {
  return (
    <div className="min-w-0">
      <dt className="text-xs font-medium text-slate-500">{label}</dt>
      <dd className="break-words text-slate-800">{value}</dd>
    </div>
  );
}
