import { formatFileSize, formatTimestamp } from "../format";
import type { VideoInfo } from "../api/video";
import ModelsTable from "./ModelsTable";

type VideoSectionProps = {
  videoInfo: VideoInfo | null;
  videoError: string | null;
  videoDuration: number | null;
  videoRef: React.RefObject<HTMLVideoElement | null>;
  onDurationLoaded: (duration: number) => void;
};

/**
 * Plays the fixed input video from the workspace `inputs` folder.
 *
 * Uploading is disabled for the demo: the curation pipeline always runs against
 * that same file, so letting the UI point at a different one would be
 * misleading. The picker and drop zone are kept below, commented out, for when
 * uploads become real.
 */
export default function VideoSection({
  videoInfo,
  videoError,
  videoDuration,
  videoRef,
  onDurationLoaded,
}: VideoSectionProps) {
  return (
    <section className="p-3">
      <p className="text-sm text-slate-500">Fixed demo source video, loaded from the workspace inputs folder.</p>

      {/*
        Video upload is disabled for the demo. Restore this block, along with
        the `onSelectVideo` prop and the object-URL handling in App.tsx, to let
        the user pick their own file again.

        <label htmlFor="video-file-input" className="sr-only">
          Choose a video file
        </label>
        <input
          id="video-file-input"
          ref={inputRef}
          type="file"
          accept="video/*"
          className="sr-only"
          onChange={(event) => {
            handleFiles(event.target.files);
            event.target.value = "";
          }}
        />

        <div
          onDragOver={(event) => {
            event.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={(event) => {
            event.preventDefault();
            setIsDragging(false);
            handleFiles(event.dataTransfer.files);
          }}
          className="mt-3 flex w-full flex-col items-center justify-center gap-2 rounded-md border-2 border-dashed px-3 py-6 text-center"
        >
          <p className="text-sm font-medium text-slate-700">
            Drag and drop a video here
          </p>
          <button type="button" onClick={() => inputRef.current?.click()}>
            Browse file
          </button>
        </div>
      */}

      {videoError ? (
        <p className="mt-3 rounded-md border border-amber-200 bg-amber-50 px-3 py-2 text-sm text-amber-800">
          {videoError}
        </p>
      ) : !videoInfo ? (
        <p className="mt-3 rounded-md border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-slate-500">
          No MP4 found in the workspace inputs folder.
        </p>
      ) : (
        <div className="mt-3 space-y-2">
          <video
            ref={videoRef}
            src={videoInfo.url}
            controls
            preload="metadata"
            onLoadedMetadata={(event) => onDurationLoaded(event.currentTarget.duration)}
            className="aspect-video max-h-full w-full max-w-full rounded-md bg-black object-contain"
          />

          <dl className="grid grid-cols-1 gap-x-4 gap-y-1.5 text-sm sm:grid-cols-2">
            <MetaItem label="Filename" value={videoInfo.name} />
            <MetaItem label="Duration" value={formatTimestamp(videoDuration)} />
            <MetaItem
              label="File size"
              value={videoInfo.sizeBytes === null ? "—" : formatFileSize(videoInfo.sizeBytes)}
            />
            <MetaItem label="Format" value="video/mp4" />
            <MetaItem label="Status" value="Ready" />
          </dl>
        </div>
      )}

      <div className="mt-4 border-t border-slate-200 pt-3">
        <ModelsTable />
      </div>
    </section>
  );
}

function MetaItem({ label, value }: { label: string; value: string }) {
  return (
    <div className="min-w-0">
      <dt className="text-xs font-medium text-slate-500">{label}</dt>
      <dd className="break-words text-slate-800">{value}</dd>
    </div>
  );
}
