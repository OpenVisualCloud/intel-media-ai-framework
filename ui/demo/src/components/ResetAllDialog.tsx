// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { useState } from "react";
import { resetAll } from "../api/video";

type ResetAllDialogProps = {
  onClose: () => void;
  onDone: () => void;
};

/** Confirms Reset All, listing what goes, with the uploaded video as an opt-out. */
export default function ResetAllDialog({ onClose, onDone }: ResetAllDialogProps) {
  const [deleteVideo, setDeleteVideo] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const confirm = () => {
    setBusy(true);
    setError(null);
    resetAll(deleteVideo)
      .then(onDone)
      .catch((reason: unknown) => {
        setError(reason instanceof Error ? reason.message : String(reason));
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
          Reset All?
        </h2>
        <p className="mt-1 text-sm text-slate-600">This permanently deletes:</p>
        <ul className="mt-2 list-disc space-y-1 pl-5 text-sm text-slate-700">
          <li>The search index: frames, captions, detections and events</li>
          <li>Extracted frame images</li>
          <li>This chat, its search results and execution trace</li>
        </ul>
        <label className="mt-3 flex items-center gap-2 text-sm text-slate-800">
          <input
            type="checkbox"
            checked={deleteVideo}
            disabled={busy}
            onChange={(event) => setDeleteVideo(event.target.checked)}
          />
          Also delete the uploaded video
        </label>
        <p className="mt-2 text-xs text-slate-500">Audit records and the embedding model choice are kept.</p>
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
            {busy ? "Resetting…" : "Reset All"}
          </button>
        </div>
      </div>
    </div>
  );
}
