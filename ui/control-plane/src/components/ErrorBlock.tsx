// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { AlertTriangle, RotateCw } from "lucide-react";

interface ErrorBlockProps {
  message?: string;
  onRetry?: () => void;
}

export function ErrorBlock({ message = "Unable to load this section.", onRetry }: ErrorBlockProps) {
  return (
    <div
      role="alert"
      className="flex flex-wrap items-center justify-between gap-3 rounded-md border border-red-200 bg-red-50 px-4 py-3"
    >
      <p className="flex items-center gap-2 text-sm text-red-800">
        <AlertTriangle size={16} aria-hidden="true" />
        {message}
      </p>
      {onRetry ? (
        <button
          type="button"
          onClick={onRetry}
          className="inline-flex items-center gap-2 rounded-md bg-white px-3 py-1.5 text-sm font-medium text-red-800 ring-1 ring-inset ring-red-200 hover:bg-red-100"
        >
          <RotateCw size={14} aria-hidden="true" />
          Retry
        </button>
      ) : null}
    </div>
  );
}
