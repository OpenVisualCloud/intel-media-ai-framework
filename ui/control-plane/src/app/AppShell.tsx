import { NavLink, Outlet } from "react-router-dom";
import { LogOut, RefreshCw } from "lucide-react";
import { ROUTER_BASENAME, getDataSourceLabel, getPlatformProfileLabel, runtimeConfig } from "../config/runtimeConfig";
import { navigationItems } from "./navigation";

function RefreshButton() {
  // A full reload discards every cached reading, so the next render reflects
  // the platform as it is at that moment.
  const refresh = () => window.location.reload();

  return (
    <button
      type="button"
      onClick={refresh}
      className="flex items-center gap-1.5 rounded-full px-2.5 py-1 font-medium text-[var(--color-ink-muted)] ring-1 ring-inset ring-[var(--color-line)] transition-colors hover:bg-slate-50 hover:text-[var(--color-ink)]"
    >
      <RefreshCw size={12} aria-hidden="true" />
      Refresh status
    </button>
  );
}

function SignOutButton() {
  const signOut = async () => {
    await fetch(`${ROUTER_BASENAME.replace(/\/$/, "")}/api/logout`, { method: "POST" });
    window.location.reload();
  };

  return (
    <button
      type="button"
      onClick={signOut}
      className="flex items-center gap-1.5 rounded-full px-2.5 py-1 font-medium text-[var(--color-ink-muted)] ring-1 ring-inset ring-[var(--color-line)] transition-colors hover:bg-slate-50 hover:text-[var(--color-ink)]"
    >
      <LogOut size={12} aria-hidden="true" />
      Sign out
    </button>
  );
}

function Header() {
  const isLive = runtimeConfig.app.dataSourceMode === "live";

  return (
    <header className="sticky top-0 z-10 flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-line)] bg-[var(--color-surface)] px-6 py-3">
      <div className="flex items-baseline gap-3">
        <span className="text-base font-semibold tracking-tight text-[var(--color-ink)]">
          {runtimeConfig.app.productName}
        </span>
        <span className="text-xs text-[var(--color-ink-muted)]">Intel Media AI Framework</span>
      </div>
      <div className="flex items-center gap-2 text-xs">
        {isLive ? <RefreshButton /> : null}
        <span className="rounded-full bg-slate-100 px-2.5 py-1 font-medium text-[var(--color-ink)] ring-1 ring-inset ring-[var(--color-line)]">
          <span className="sr-only">Environment: </span>
          {runtimeConfig.app.environmentName}
        </span>
        <span className="rounded-full bg-slate-100 px-2.5 py-1 font-medium text-[var(--color-ink)] ring-1 ring-inset ring-[var(--color-line)]">
          <span className="sr-only">Platform: </span>
          {getPlatformProfileLabel()}
        </span>
        <span
          className={[
            "rounded-full px-2.5 py-1 font-medium ring-1 ring-inset",
            isLive ? "bg-emerald-50 text-emerald-800 ring-emerald-200" : "bg-sky-50 text-sky-800 ring-sky-200",
          ].join(" ")}
        >
          <span className="sr-only">Data source: </span>
          {getDataSourceLabel()}
        </span>
        <SignOutButton />
      </div>
    </header>
  );
}

function Sidebar() {
  return (
    <nav
      aria-label="Primary"
      className="shrink-0 border-b border-[var(--color-line)] bg-[var(--color-surface)] px-3 py-4 md:h-full md:w-64 md:border-r md:border-b-0"
    >
      <ul className="flex flex-wrap gap-1 md:flex-col">
        {navigationItems.map((item) => {
          const Icon = item.icon;
          return (
            <li key={item.id}>
              <NavLink
                to={item.path}
                end={item.path === "/"}
                className={({ isActive }) =>
                  [
                    "flex items-center gap-2.5 rounded-md px-3 py-2 text-sm transition-colors",
                    isActive
                      ? "bg-[var(--color-brand)]/10 font-semibold text-[var(--color-brand-strong)]"
                      : "text-[var(--color-ink-muted)] hover:bg-slate-50 hover:text-[var(--color-ink)]",
                  ].join(" ")
                }
              >
                <Icon size={16} aria-hidden="true" />
                <span>{item.label}</span>
                {item.comingLater ? (
                  <span className="ml-auto rounded-full bg-slate-100 px-2 py-0.5 text-[10px] font-medium text-[var(--color-ink-muted)]">
                    Coming later
                  </span>
                ) : null}
              </NavLink>
            </li>
          );
        })}
      </ul>
    </nav>
  );
}

export function AppShell() {
  return (
    <div className="flex min-h-full flex-col">
      <Header />
      <div className="flex flex-1 flex-col md:flex-row">
        <Sidebar />
        <main className="min-w-0 flex-1 px-5 py-6 md:px-8">
          <div className="mx-auto flex max-w-6xl flex-col gap-6">
            <Outlet />
          </div>
        </main>
      </div>
    </div>
  );
}
