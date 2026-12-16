// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

/**
 * Shown when the runtime configuration cannot be loaded or is invalid.
 * Must not import anything that reads `runtimeConfig`.
 */
export function ConfigurationError({ message }: { message: string }) {
  return (
    <main className="mx-auto mt-24 max-w-xl rounded-md border border-[var(--color-line)] bg-[var(--color-surface)] p-6">
      <h1 className="text-base font-semibold text-[var(--color-ink)]">The control plane could not start</h1>
      <p role="alert" className="mt-3 text-sm text-[var(--color-ink)]">
        {message}
      </p>
      <p className="mt-3 text-sm text-[var(--color-ink-muted)]">
        Check the IMF_* environment values supplied to the control plane and reload the page.
      </p>
    </main>
  );
}
