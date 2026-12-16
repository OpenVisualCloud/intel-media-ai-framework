// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useState } from "react";

type Model = { name: string; mode: string | null };

/**
 * Every model LiteLLM serves, read once from the demo server's /models route.
 *
 * Shown beside the source video because it describes the platform rather than
 * any one run's output.
 */
export default function ModelsTable() {
  const [models, setModels] = useState<Model[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    fetch("/models", { signal: controller.signal })
      .then(async (response) => {
        const body = (await response.json()) as { models?: Model[]; error?: string };
        if (!response.ok) throw new Error(body.error ?? `HTTP ${response.status}`);
        setModels(body.models ?? []);
      })
      .catch((reason: unknown) => {
        if (controller.signal.aborted) return;
        setError(reason instanceof Error ? reason.message : String(reason));
      });
    return () => controller.abort();
  }, []);

  return (
    <section>
      <h3 className="text-sm font-medium text-slate-700">Models</h3>
      <p className="mt-0.5 text-xs text-slate-500">Models served through the LiteLLM gateway.</p>

      {error ? (
        <p role="alert" className="mt-2 text-xs text-red-700">
          {error}
        </p>
      ) : models === null ? (
        <p className="mt-2 text-xs text-slate-400">Loading…</p>
      ) : (
        <div className="mt-2 overflow-x-auto rounded-md border border-slate-200">
          <table className="w-full border-collapse text-sm">
            <caption className="sr-only">Models by name and mode</caption>
            <thead>
              <tr className="bg-slate-50 text-left">
                <Th>Model</Th>
                <Th>Mode</Th>
              </tr>
            </thead>
            <tbody>
              {models.map((model) => (
                <tr key={model.name} className="border-t border-slate-200 align-top">
                  <td className="px-3 py-2 font-medium break-all text-slate-800">{model.name}</td>
                  <td className="px-3 py-2 text-slate-600">{model.mode ?? "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

function Th({ children }: { children: React.ReactNode }) {
  return (
    <th scope="col" className="px-3 py-2 text-xs font-medium text-slate-500">
      {children}
    </th>
  );
}
