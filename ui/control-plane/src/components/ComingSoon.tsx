// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { CalendarClock } from "lucide-react";

interface ComingSoonProps {
  title: string;
  description: string;
  /** Concepts listed for orientation only. They imply no V0 functionality. */
  plannedCapabilities?: string[];
}

export function ComingSoon({ title, description, plannedCapabilities }: ComingSoonProps) {
  return (
    <section className="rounded-lg border border-[var(--color-line)] bg-[var(--color-surface)] p-8 shadow-sm">
      <div className="flex items-start gap-3">
        <CalendarClock size={20} className="mt-0.5 text-[var(--color-ink-muted)]" aria-hidden="true" />
        <div>
          <h2 className="text-base font-semibold text-[var(--color-ink)]">{title}</h2>
          <p className="mt-1 max-w-2xl text-sm text-[var(--color-ink-muted)]">{description}</p>
          {plannedCapabilities?.length ? (
            <ul className="mt-4 grid gap-2 text-sm text-[var(--color-ink-muted)] sm:grid-cols-2">
              {plannedCapabilities.map((capability) => (
                <li
                  key={capability}
                  className="rounded-md bg-slate-50 px-3 py-2 ring-1 ring-inset ring-[var(--color-line)]"
                >
                  {capability}
                </li>
              ))}
            </ul>
          ) : null}
        </div>
      </div>
    </section>
  );
}
