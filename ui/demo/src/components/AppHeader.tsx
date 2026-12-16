// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useState, type FormEvent } from "react";
import { FLOW_ID, getFlowId, setFlowId } from "../api/flow";

type AppHeaderProps = {
  onNewSession: () => void;
  onResetLayout: () => void;
  onResetAll: () => void;
};

const BUTTON_CLASS =
  "rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-sm font-medium text-slate-700 hover:bg-slate-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-slate-900 disabled:cursor-not-allowed disabled:opacity-50";

/** The LangFlow flow every query runs. Locked once saved; Edit unlocks it, and an empty value means the default flow. */
function FlowField() {
  const [value, setValue] = useState(getFlowId);
  const [editing, setEditing] = useState(false);
  const [defaultId, setDefaultId] = useState("");

  // Nothing picked: show the default flow's ID (LANGFLOW_FLOW_ID), which only the server knows.
  useEffect(() => {
    if (getFlowId()) return;
    fetch("/langflow/flow")
      .then((response) => (response.ok ? response.json() : null))
      .then((flow: { id?: unknown } | null) => {
        const id = flow?.id;
        if (typeof id !== "string") return;
        setDefaultId(id);
        setValue((current) => current || id);
      })
      .catch(() => undefined);
  }, []);
  const flowId = value.trim();
  const valid = flowId === "" || FLOW_ID.test(flowId);

  const save = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!valid) return;
    // Saving the default's ID must not pin it: a reinstall gives the default flow a new ID.
    setFlowId(flowId === defaultId ? "" : flowId);
    setValue(flowId);
    setEditing(false);
  };

  return (
    <form onSubmit={save} className="flex items-center gap-2">
      <label htmlFor="flow-id" className="text-sm font-medium text-slate-700">
        Flow
      </label>
      <input
        id="flow-id"
        value={value}
        onChange={(event) => setValue(event.target.value)}
        disabled={!editing}
        placeholder="Flow ID"
        aria-invalid={!valid}
        title={
          editing ? "A LangFlow flow ID or endpoint name. Leave empty for the default flow." : "Press Edit to change."
        }
        className="w-72 rounded-md border border-slate-300 px-2.5 py-1.5 font-mono text-xs text-slate-900 disabled:bg-slate-100 disabled:text-slate-500 aria-invalid:border-red-500 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-slate-900"
      />
      {/* Distinct keys: one button must not turn into the submit button mid-click. */}
      {editing ? (
        <button key="save" type="submit" disabled={!valid} className={BUTTON_CLASS}>
          Save
        </button>
      ) : (
        <button key="edit" type="button" onClick={() => setEditing(true)} className={BUTTON_CLASS}>
          Edit
        </button>
      )}
    </form>
  );
}

export default function AppHeader({ onNewSession, onResetLayout, onResetAll }: AppHeaderProps) {
  return (
    <header className="border-b border-slate-200 bg-white">
      <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-2">
        <div className="min-w-0">
          <h1 className="truncate text-base font-semibold text-slate-900">
            Intel® Media AI Framework Video Intelligence Demo
          </h1>
          <p className="truncate text-xs text-slate-500">Agentic video curation and search</p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <FlowField />
          <button type="button" onClick={onResetLayout} className={BUTTON_CLASS}>
            Reset layout
          </button>
          <button
            type="button"
            onClick={onNewSession}
            title="Start a fresh LangFlow chat and clear every panel."
            className={BUTTON_CLASS}
          >
            New Session
          </button>
          <button
            type="button"
            onClick={onResetAll}
            title="Delete the search index, extracted frames and chat, and optionally the uploaded video. Asks first."
            className={`${BUTTON_CLASS} border-red-300 text-red-700 hover:bg-red-50`}
          >
            Reset All
          </button>
          <a href="/logout" className={BUTTON_CLASS}>
            Log out
          </a>
        </div>
      </div>
    </header>
  );
}
