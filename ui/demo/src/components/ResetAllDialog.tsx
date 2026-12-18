// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { useState } from "react";
import { resetAll, uploadVideo } from "../api/video";
import { useUploadLabel } from "./useUploadLabel";

type ResetAllDialogProps = {
  /** Set to replace the video: upload it, then Reset All (the upload already removes the old video). */
  file?: File;
  onClose: () => void;
  onDone: () => void;
};

/** Confirms Reset All (or a video replacement, which includes it), listing what goes. */
export default function ResetAllDialog({ file, onClose, onDone }: ResetAllDialogProps) {
  const [deleteVideo, setDeleteVideo] = useState(true);
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState<number | null>(null);
  const uploadLabel = useUploadLabel(progress);
  const [uploaded, setUploaded] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const confirm = () => {
    setBusy(true);
    setError(null);
    // Upload first, so a rejected file deletes nothing; a retry after a failed reset skips it.
    let upload = Promise.resolve();
    if (file && !uploaded) {
      setProgress(0);
      upload = uploadVideo(file, setProgress).then(() => {
        setUploaded(true);
        setProgress(null);
      });
    }
    upload
      .then(() => resetAll(file ? false : deleteVideo))
      .then(onDone)
      .catch((reason: unknown) => {
        setError(reason instanceof Error ? reason.message : String(reason));
        setProgress(null);
        setBusy(false);
      });
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/40 p-4"
      onClick={busy ? undefined : onClose}
      onKeyDown={(event) => event.key === "Escape" && !busy && onClose()}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="reset-all-title"
        className="w-full max-w-md rounded-lg bg-white p-4 shadow-xl"
        onClick={(event) => event.stopPropagation()}
      >
        <h2 id="reset-all-title" className="text-base font-semibold text-slate-900">
          {file ? "Replace video?" : "Reset All?"}
        </h2>
        <p className="mt-1 text-sm text-slate-600">This permanently deletes:</p>
        <ul className="mt-2 list-disc space-y-1 pl-5 text-sm text-slate-700">
          {file && (
            <li className="break-words">
              The current video, replaced by <span className="font-medium">{file.name}</span>
            </li>
          )}
          <li>The search index: frames, captions, detections and events</li>
          <li>This chat, its search results and execution trace</li>
        </ul>
        {!file && (
          <label className="mt-3 flex items-center gap-2 text-sm text-slate-800">
            <input
              type="checkbox"
              checked={deleteVideo}
              disabled={busy}
              onChange={(event) => setDeleteVideo(event.target.checked)}
            />
            Also delete the uploaded video
          </label>
        )}
        {progress !== null && (
          <>
            <progress
              value={progress}
              max={1}
              aria-label="Upload progress"
              className="mt-3 h-2 w-full accent-blue-600"
            />
            <p className="mt-1 h-5 truncate text-sm text-slate-700 tabular-nums">{uploadLabel}</p>
          </>
        )}
        <p className="mt-2 text-xs text-slate-500">
          Frame images, audit records and the embedding model choice are kept.
        </p>
        {error && (
          <p role="alert" className="mt-2 text-sm text-red-700">
            {error}
          </p>
        )}
        <div className="mt-4 flex justify-end gap-2">
          <button
            type="button"
            autoFocus
            onClick={onClose}
            disabled={busy}
            className="rounded-md border border-slate-300 px-3 py-1.5 text-sm font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
          >
            Cancel
          </button>
          <button
            type="button"
            onClick={confirm}
            disabled={busy}
            className="rounded-md bg-red-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-red-700 disabled:opacity-50"
          >
            {progress !== null ? "Uploading…" : busy ? "Resetting…" : file ? "Replace and reset" : "Reset All"}
          </button>
        </div>
      </div>
    </div>
  );
}
