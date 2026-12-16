// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

interface LoadingBlockProps {
  label?: string;
  rows?: number;
}

/** Skeleton placeholder. Never renders a false "Unavailable" state. */
export function LoadingBlock({ label = "Loading summary", rows = 3 }: LoadingBlockProps) {
  return (
    <div role="status" aria-live="polite" className="space-y-3">
      <span className="sr-only">{label}</span>
      {Array.from({ length: rows }).map((_, index) => (
        <div key={index} className="h-10 w-full animate-pulse rounded-md bg-slate-100" aria-hidden="true" />
      ))}
    </div>
  );
}
