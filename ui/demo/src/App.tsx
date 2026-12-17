// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { useCallback, useEffect, useRef, useState } from "react";
import { fetchFrames } from "./api/frames";
import { runLangFlowStream } from "./api/langflow";
import { resetTraceHistory } from "./api/traces";
import { fetchVideoInfo, type VideoInfo } from "./api/video";
import AppHeader from "./components/AppHeader";
import ResetAllDialog from "./components/ResetAllDialog";
import ChatPanel from "./components/ChatPanel";
import ExtractedFramesSection from "./components/ExtractedFramesSection";
import FrameJsonSection from "./components/FrameJsonSection";
import LangFlowExecutionSection from "./components/LangFlowExecutionSection";
import ResultsSection from "./components/ResultsSection";
import VideoSection from "./components/VideoSection";
import DockPanel from "./workspace/DockPanel";
import DockWorkspace, { type DockWorkspaceHandle } from "./workspace/DockWorkspace";
import type { ChatMessage, ExecutionReport, FrameResult, SearchResult } from "./types/demo";

/** How often the workspace is re-scanned while a flow is running. */
const FRAME_POLL_MS = 3000;

/**
 * Indexing can land slightly after LangFlow returns, so keep polling briefly
 * once the run reports completion.
 */
const FRAME_SETTLE_MS = 15000;

export default function App() {
  const [sessionId, setSessionId] = useState(() => crypto.randomUUID());
  const [videoInfo, setVideoInfo] = useState<VideoInfo | null>(null);
  const [videoError, setVideoError] = useState<string | null>(null);
  const [videoDuration, setVideoDuration] = useState<number | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [frames, setFrames] = useState<FrameResult[]>([]);
  const [framesError, setFramesError] = useState<string | null>(null);
  const [frameRuns, setFrameRuns] = useState<string[]>([]);
  const [frameScope, setFrameScope] = useState<"run" | "latest" | "none">("none");
  // Wall-clock moment the current query was sent; used to pick the frames the
  // pipeline indexed for it.
  const [runStartedAt, setRunStartedAt] = useState<number | null>(null);
  const [executionReport, setExecutionReport] = useState<ExecutionReport | null>(null);
  const [response, setResponse] = useState("");
  const [searchResults, setSearchResults] = useState<SearchResult[]>([]);
  // Set when a search ran but its hits could not be read back, so a broken
  // extractor is never shown as an empty panel.
  const [searchError, setSearchError] = useState<string | null>(null);
  const [isExecuting, setIsExecuting] = useState(false);

  const videoRef = useRef<HTMLVideoElement>(null);
  const abortRef = useRef<AbortController | null>(null);
  const workspaceRef = useRef<DockWorkspaceHandle>(null);

  // The input video is the newest MP4 in the workspace inputs folder; an upload
  // lands there, so reloading the info picks it up.
  const loadVideo = useCallback(() => {
    void fetchVideoInfo()
      .then((info) => {
        setVideoInfo(info);
        setVideoDuration(null);
        setVideoError(null);
      })
      .catch((error: unknown) => {
        setVideoError(error instanceof Error ? error.message : String(error));
      });
  }, []);

  useEffect(loadVideo, [loadVideo]);

  const refreshFrames = useCallback(async () => {
    try {
      const snapshot = await fetchFrames(runStartedAt);
      setFrames(snapshot.frames);
      setFrameRuns(snapshot.runs);
      setFrameScope(snapshot.scope);
      setFramesError(null);
    } catch (error) {
      if (error instanceof DOMException && error.name === "AbortError") return;
      setFramesError(error instanceof Error ? error.message : String(error));
    }
  }, [runStartedAt]);

  // Frames are indexed progressively, so poll while the flow runs and for a
  // short while afterwards.
  useEffect(() => {
    void refreshFrames();

    const timer = setInterval(() => void refreshFrames(), FRAME_POLL_MS);
    if (isExecuting) return () => clearInterval(timer);

    const settle = setTimeout(() => clearInterval(timer), FRAME_SETTLE_MS);
    return () => {
      clearInterval(timer);
      clearTimeout(settle);
    };
  }, [isExecuting, refreshFrames]);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  function newSession() {
    abortRef.current?.abort();
    abortRef.current = null;

    resetTraceHistory(sessionId);
    setSessionId(crypto.randomUUID());
    setIsExecuting(false);

    setMessages([]);
    setFrames([]);
    setFrameRuns([]);
    setFrameScope("none");
    setRunStartedAt(null);
    setExecutionReport(null);
    setResponse("");
    setSearchResults([]);
    setSearchError(null);
  }

  const [resetOpen, setResetOpen] = useState(false);
  // A picked replacement video awaiting confirmation; it opens the same dialog.
  const [pendingUpload, setPendingUpload] = useState<File | null>(null);

  async function send(query: string, display: string) {
    const controller = new AbortController();
    abortRef.current = controller;

    const assistantId = crypto.randomUUID();

    setMessages((current) => [
      ...current,
      { id: crypto.randomUUID(), role: "user", content: display },
      {
        id: assistantId,
        role: "assistant",
        content: "",
        steps: [],
        pending: true,
      },
    ]);
    setIsExecuting(true);
    setExecutionReport({ status: "Running" });
    // Anything the pipeline writes from now on belongs to this query.
    setRunStartedAt(Date.now());

    function updateAssistant(patch: Partial<ChatMessage>) {
      setMessages((current) =>
        current.map((message) => (message.id === assistantId ? { ...message, ...patch } : message)),
      );
    }

    try {
      const result = await runLangFlowStream(
        { sessionId, query },
        { onStep: (steps) => updateAssistant({ steps }) },
        controller.signal,
      );

      updateAssistant({
        content: result.answer,
        reasoning: result.reasoning ?? null,
        steps: result.steps ?? [],
        pending: false,
      });
      setResponse(result.answer);
      if (result.search.searched) {
        setSearchResults(result.search.results);
        setSearchError(result.search.problem ?? null);
      } else {
        // Nothing was searched, so the panel keeps whatever it holds; only the
        // note about why that cannot be confirmed changes.
        setSearchError(result.search.problem ?? null);
      }
      if (result.executionReport) setExecutionReport(result.executionReport);
    } catch (error) {
      const aborted = error instanceof DOMException && error.name === "AbortError";
      if (aborted) setExecutionReport({ status: "Stopped" });
      const detail = error instanceof Error ? error.message : String(error);
      updateAssistant({
        content: aborted ? "Request stopped." : `Request failed. ${detail}`,
        pending: false,
      });
      if (!aborted) setExecutionReport({ status: "Failed" });
    } finally {
      if (abortRef.current === controller) abortRef.current = null;
      setIsExecuting(false);
    }
  }

  function stop() {
    abortRef.current?.abort();
  }

  function jumpToTimestamp(timestamp: number) {
    const video = videoRef.current;
    if (!video) return;
    video.currentTime = timestamp;
    void video.play();
  }

  return (
    <div className="flex h-full min-h-screen flex-col bg-slate-100 text-slate-900">
      <AppHeader
        onNewSession={newSession}
        onResetLayout={() => workspaceRef.current?.resetLayout()}
        onResetAll={() => setResetOpen(true)}
      />
      {(resetOpen || pendingUpload) && (
        <ResetAllDialog
          file={pendingUpload ?? undefined}
          onClose={() => {
            setResetOpen(false);
            setPendingUpload(null);
            // The upload may have landed even if the reset after it failed.
            loadVideo();
          }}
          onDone={() => {
            setResetOpen(false);
            setPendingUpload(null);
            newSession();
            loadVideo();
          }}
        />
      )}

      <main className="min-h-0 flex-1 p-2">
        <DockWorkspace ref={workspaceRef}>
          <DockPanel id="chat" title="User Chat">
            <ChatPanel
              sessionId={sessionId}
              messages={messages}
              isExecuting={isExecuting}
              onSend={send}
              onStop={stop}
            />
          </DockPanel>

          <DockPanel id="video" title="Video">
            <VideoSection
              videoInfo={videoInfo}
              videoError={videoError}
              videoDuration={videoDuration}
              videoRef={videoRef}
              onDurationLoaded={setVideoDuration}
              onPick={setPendingUpload}
              onUploaded={loadVideo}
            />
          </DockPanel>

          <DockPanel id="results" title="Intel Media AI Framework Results">
            <ResultsSection
              response={response}
              searchResults={searchResults}
              searchError={searchError}
              canJumpToVideo={Boolean(videoInfo)}
              onJumpToTimestamp={jumpToTimestamp}
            />
          </DockPanel>

          <DockPanel id="frames" title="Extracted Frames">
            <ExtractedFramesSection
              frames={frames}
              error={framesError}
              isPolling={isExecuting}
              runs={frameRuns}
              scope={frameScope}
              onRefresh={() => void refreshFrames()}
            />
          </DockPanel>

          <DockPanel id="frame-json" title="Curation JSON">
            <FrameJsonSection frames={frames} />
          </DockPanel>

          <DockPanel id="execution" title="LangFlow Execution">
            <LangFlowExecutionSection executionReport={executionReport} />
          </DockPanel>
        </DockWorkspace>
      </main>
    </div>
  );
}
