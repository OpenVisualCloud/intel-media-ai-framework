// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { useState, type FormEvent } from "react";
import { Lock, LogIn, User } from "lucide-react";

/**
 * Shown until the server accepts a login. Must not import anything that reads
 * `runtimeConfig`, which is only loaded after sign-in.
 */
export function LoginPage({ basePath }: { basePath: string }) {
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  const submit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    setBusy(true);
    setError("");
    try {
      const response = await fetch(`${basePath}/api/login`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username: form.get("username"), password: form.get("password") }),
      });
      if (response.ok) return window.location.reload();
      const body = (await response.json().catch(() => ({}))) as { error?: string };
      setError(body.error || `Sign-in failed (HTTP ${response.status}).`);
    } catch {
      setError("The control plane did not answer.");
    }
    setBusy(false);
  };

  const field =
    "w-full rounded-md border border-[var(--color-line)] py-2 pr-3 pl-9 text-sm text-[var(--color-ink)] focus:outline-none focus:ring-2 focus:ring-[var(--color-brand)]";
  const icon = "pointer-events-none absolute top-1/2 left-3 -translate-y-1/2 text-[var(--color-ink-muted)]";

  return (
    <main className="flex min-h-screen items-center justify-center bg-slate-50 px-4">
      <div className="w-full max-w-sm rounded-xl border border-[var(--color-line)] bg-[var(--color-surface)] p-8 shadow-sm">
        <div className="flex flex-col items-center text-center">
          <span className="flex h-12 w-12 items-center justify-center rounded-full bg-[var(--color-brand)]/10 text-[var(--color-brand-strong)]">
            <Lock size={22} aria-hidden="true" />
          </span>
          <h1 className="mt-4 text-lg font-semibold text-[var(--color-ink)]">Sign in to the control plane</h1>
          <p className="mt-1 text-xs text-[var(--color-ink-muted)]">Intel Media AI Framework</p>
        </div>
        <form onSubmit={submit} className="mt-6 space-y-4">
          <label className="block text-sm font-medium text-[var(--color-ink)]">
            Username
            <span className="relative mt-1 block">
              <User size={16} aria-hidden="true" className={icon} />
              <input name="username" defaultValue="admin" autoComplete="username" required className={field} />
            </span>
          </label>
          <label className="block text-sm font-medium text-[var(--color-ink)]">
            Password
            <span className="relative mt-1 block">
              <Lock size={16} aria-hidden="true" className={icon} />
              <input
                name="password"
                type="password"
                autoComplete="current-password"
                autoFocus
                required
                className={field}
              />
            </span>
          </label>
          {error ? (
            <p
              role="alert"
              className="rounded-md bg-red-50 px-3 py-2 text-sm text-red-700 ring-1 ring-inset ring-red-200"
            >
              {error}
            </p>
          ) : null}
          <button
            type="submit"
            disabled={busy}
            className="flex w-full items-center justify-center gap-2 rounded-md bg-[var(--color-brand)] px-3 py-2 text-sm font-medium text-white transition-colors hover:bg-[var(--color-brand-strong)] disabled:opacity-60"
          >
            <LogIn size={16} aria-hidden="true" />
            {busy ? "Signing in…" : "Sign in"}
          </button>
        </form>
      </div>
    </main>
  );
}
