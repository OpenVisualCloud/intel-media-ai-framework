// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useRef, useState } from "react";
import type { AgentStep, ChatMessage } from "../types/demo";

const SUGGESTED_PROMPTS = [
  "Index the video in the workspace",
  "Check the curation job status",
  "Search for a man lying on a bed",
];

type ChatPanelProps = {
  sessionId: string;
  messages: ChatMessage[];
  isExecuting: boolean;
  /** `query` is sent to the API; `display` is what the transcript shows. */
  onSend: (query: string, display: string) => void;
  onStop: () => void;
};

export default function ChatPanel({ sessionId, messages, isExecuting, onSend, onStop }: ChatPanelProps) {
  const [query, setQuery] = useState("");
  const [copied, setCopied] = useState(false);
  const historyRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = historyRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [messages]);

  useEffect(() => {
    if (!copied) return;
    const timer = setTimeout(() => setCopied(false), 1500);
    return () => clearTimeout(timer);
  }, [copied]);

  function submit() {
    const trimmed = query.trim();
    if (!trimmed || isExecuting) return;
    onSend(trimmed, trimmed);
    setQuery("");
  }

  async function copySessionId() {
    try {
      await navigator.clipboard.writeText(sessionId);
      setCopied(true);
    } catch {
      setCopied(false);
    }
  }

  return (
    <section className="flex h-full min-h-0 min-w-0 flex-col">
      <div className="border-b border-slate-200 px-3 py-2">
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
          <span className="min-w-0 break-all">Session: {sessionId}</span>
        </div>

        <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-slate-500">
          <button
            type="button"
            onClick={copySessionId}
            className="rounded border border-slate-300 px-2 py-0.5 font-medium text-slate-600 hover:bg-slate-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-slate-900"
          >
            {copied ? "Copied" : "Copy ID"}
          </button>
        </div>
      </div>

      <div className="border-b border-slate-200 px-3 py-2">
        <p className="text-sm text-slate-600">
          Ask Intel Media AI Framework to index the workspace video, then search its content.
        </p>
        <div className="mt-2 flex flex-wrap gap-1.5">
          {SUGGESTED_PROMPTS.map((prompt) => (
            <button
              key={prompt}
              type="button"
              onClick={() => setQuery(prompt)}
              className="rounded-full border border-slate-300 px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-slate-900"
            >
              {prompt}
            </button>
          ))}
        </div>
      </div>

      <div ref={historyRef} className="min-h-0 flex-1 space-y-2 overflow-y-auto px-3 py-2">
        {messages.length === 0 ? (
          <p className="text-sm text-slate-400">No messages yet. Ask a question to start this session.</p>
        ) : (
          messages.map((message) =>
            message.role === "user" ? (
              <div key={message.id} className="flex justify-end">
                <div className="max-w-[85%] rounded-lg bg-slate-900 px-3 py-2 text-sm whitespace-pre-wrap text-white">
                  <span className="mb-1 block text-xs font-semibold opacity-70">You</span>
                  {message.content}
                </div>
              </div>
            ) : (
              <AssistantMessage key={message.id} message={message} />
            ),
          )
        )}
      </div>

      <div className="border-t border-slate-200 px-3 py-2">
        <label htmlFor="chat-input" className="sr-only">
          Ask Intel Media AI Framework about this video
        </label>
        <textarea
          id="chat-input"
          rows={3}
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && !event.shiftKey) {
              event.preventDefault();
              submit();
            }
          }}
          placeholder="Ask Intel Media AI Framework to index or search this video…"
          className="w-full resize-y rounded-md border border-slate-300 px-3 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-slate-900"
        />

        <div className="mt-2 flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs text-slate-400">Enter to send, Shift+Enter for a new line.</span>
          <div className="flex gap-2">
            {isExecuting && (
              <button
                type="button"
                onClick={onStop}
                className="rounded-md border border-slate-300 bg-white px-3 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-slate-900"
              >
                Stop
              </button>
            )}
            <button
              type="button"
              onClick={submit}
              disabled={isExecuting || query.trim().length === 0}
              className="flex items-center gap-1.5 rounded-md bg-slate-900 px-4 py-2 text-sm font-medium text-white hover:bg-slate-800 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-slate-900 disabled:cursor-not-allowed disabled:bg-slate-300"
            >
              {isExecuting && <Spinner className="h-3.5 w-3.5" />}
              {isExecuting ? "Running…" : "Send"}
            </button>
          </div>
        </div>
      </div>
    </section>
  );
}

function AssistantMessage({ message }: { message: ChatMessage }) {
  const [showReasoning, setShowReasoning] = useState(false);
  const reasoning = message.reasoning?.trim();
  const steps = (message.steps ?? []).filter((step) => step.text.trim());
  const isPending = message.pending === true;
  const hasDetail = steps.length > 0 || Boolean(reasoning);

  return (
    <div className="flex justify-start">
      <div className="max-w-[85%] min-w-0 rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-slate-800">
        <span className="mb-1 block text-xs font-semibold opacity-70">Intel Media AI Framework</span>

        {isPending ? (
          <LiveSteps steps={steps} />
        ) : (
          <>
            {hasDetail && (
              <div className="mb-2">
                <button
                  type="button"
                  onClick={() => setShowReasoning((current) => !current)}
                  aria-expanded={showReasoning}
                  className="flex items-center gap-1 rounded text-xs font-medium text-slate-500 hover:text-slate-700 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-slate-900"
                >
                  <Chevron expanded={showReasoning} />
                  View thinking process
                </button>

                <div
                  className={`grid transition-all duration-200 ease-out ${
                    showReasoning ? "grid-rows-[1fr] opacity-100" : "grid-rows-[0fr] opacity-0"
                  }`}
                >
                  <div className="overflow-hidden">
                    <div className="mt-1.5 max-h-56 space-y-2 overflow-y-auto rounded border border-slate-200 bg-white px-2 py-1.5">
                      {steps.map((step) => (
                        <div key={step.id}>
                          <p className="text-[11px] font-semibold text-slate-500">{step.agent}</p>
                          <p className="text-xs leading-relaxed whitespace-pre-wrap text-slate-500">
                            {stripThinkTags(step.text)}
                          </p>
                        </div>
                      ))}

                      {reasoning && (
                        <div>
                          {steps.length > 0 && <p className="text-[11px] font-semibold text-slate-500">Reasoning</p>}
                          <p className="text-xs leading-relaxed whitespace-pre-wrap text-slate-500">{reasoning}</p>
                        </div>
                      )}
                    </div>
                  </div>
                </div>
              </div>
            )}

            <p className="whitespace-pre-wrap">{message.content}</p>
          </>
        )}
      </div>
    </div>
  );
}

function LiveSteps({ steps }: { steps: AgentStep[] }) {
  const latest = steps[steps.length - 1];
  const elapsed = useElapsedSeconds();

  return (
    <div className="space-y-1.5">
      <p className="flex items-center gap-1.5 text-xs font-medium text-slate-500">
        <Spinner />
        <span>{latest ? `${latest.agent} is working…` : "Running…"}</span>
        <span className="ml-auto tabular-nums text-slate-400">{formatElapsed(elapsed)}</span>
      </p>

      {steps.map((step) => (
        <div key={step.id} className="rounded border border-slate-200 bg-white px-2 py-1.5">
          <p className="text-[11px] font-semibold text-slate-500">{step.agent}</p>
          <p className="max-h-24 overflow-y-auto text-xs leading-relaxed whitespace-pre-wrap text-slate-500">
            {stripThinkTags(step.text)}
          </p>
        </div>
      ))}
    </div>
  );
}

/** Seconds since the component mounted, i.e. since the run started. */
function useElapsedSeconds(): number {
  const startedAt = useRef(Date.now());
  const [seconds, setSeconds] = useState(0);

  useEffect(() => {
    const timer = setInterval(() => {
      setSeconds(Math.floor((Date.now() - startedAt.current) / 1000));
    }, 1000);
    return () => clearInterval(timer);
  }, []);

  return seconds;
}

function formatElapsed(seconds: number): string {
  const minutes = Math.floor(seconds / 60);
  const rest = seconds % 60;
  return `${minutes}:${String(rest).padStart(2, "0")}`;
}

function Spinner({ className = "h-3 w-3" }: { className?: string }) {
  return (
    <svg className={`shrink-0 animate-spin ${className}`} viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <circle cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="3" className="opacity-25" />
      <path d="M12 2a10 10 0 0 1 10 10" stroke="currentColor" strokeWidth="3" strokeLinecap="round" />
    </svg>
  );
}

function stripThinkTags(text: string): string {
  return text
    .replaceAll("&lt;think&gt;", "")
    .replaceAll("&lt;/think&gt;", "")
    .replaceAll("<think>", "")
    .replaceAll("</think>", "")
    .trim();
}

function Chevron({ expanded }: { expanded: boolean }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className={`h-3.5 w-3.5 transition-transform duration-200 ${expanded ? "rotate-90" : ""}`}
    >
      <path d="m9 18 6-6-6-6" />
    </svg>
  );
}
