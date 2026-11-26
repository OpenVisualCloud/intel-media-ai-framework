type AppHeaderProps = {
  onNewSession: () => void;
  onResetLayout: () => void;
};

const BUTTON_CLASS =
  "rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-sm font-medium text-slate-700 hover:bg-slate-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-slate-900 disabled:cursor-not-allowed disabled:opacity-50";

export default function AppHeader({ onNewSession, onResetLayout }: AppHeaderProps) {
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
        </div>
      </div>
    </header>
  );
}
