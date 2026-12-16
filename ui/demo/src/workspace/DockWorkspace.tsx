// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import {
  DockviewReact,
  themeLight,
  type DockviewApi,
  type DockviewReadyEvent,
  type IDockviewPanelProps,
} from "dockview-react";
import "dockview-react/dist/styles/dockview.css";
import {
  Children,
  createContext,
  isValidElement,
  useContext,
  useEffect,
  useImperativeHandle,
  useRef,
  type ReactNode,
  type Ref,
} from "react";
import DockPanel, { type DockPanelProps } from "./DockPanel";
import { clearLayout, loadLayout, saveLayout } from "./layout";

export type DockWorkspaceHandle = {
  resetLayout: () => void;
};

type DockWorkspaceProps = {
  children: ReactNode;
  ref?: Ref<DockWorkspaceHandle>;
};

type PanelSpec = {
  id: string;
  title: string;
  node: ReactNode;
};

/**
 * Panel content is supplied through context rather than dockview parameters so
 * that panels re-render with fresh application state without being remounted
 * when they are moved, resized or switched between tabs.
 */
const PanelContentContext = createContext<Record<string, ReactNode>>({});

function PanelRenderer(props: IDockviewPanelProps) {
  const content = useContext(PanelContentContext);
  return <>{content[props.api.id] ?? null}</>;
}

const COMPONENTS = { panel: PanelRenderer };

/**
 * Owns panel layout only: docking, tab grouping, resizing, persistence and
 * reset. It holds no business data and makes no API calls.
 */
export default function DockWorkspace({ children, ref }: DockWorkspaceProps) {
  const panels = readPanels(children);
  const apiRef = useRef<DockviewApi | null>(null);
  const panelsRef = useRef<PanelSpec[]>(panels);
  panelsRef.current = panels;

  const content: Record<string, ReactNode> = {};
  for (const panel of panels) content[panel.id] = panel.node;

  useImperativeHandle(ref, () => ({
    resetLayout: () => {
      clearLayout();
      const api = apiRef.current;
      if (!api) return;
      api.clear();
      buildDefaultLayout(api, panelsRef.current);
    },
  }));

  // Keep tab titles in sync if a panel title changes.
  useEffect(() => {
    const api = apiRef.current;
    if (!api) return;
    for (const panel of panels) {
      const existing = api.getPanel(panel.id);
      if (existing && existing.title !== panel.title) {
        existing.api.setTitle(panel.title);
      }
    }
  });

  function onReady(event: DockviewReadyEvent) {
    const api = event.api;
    apiRef.current = api;

    const saved = loadLayout(panelsRef.current.map((panel) => panel.id));
    let restored = false;

    if (saved) {
      try {
        api.fromJSON(saved);
        restored = true;
      } catch {
        api.clear();
      }
    }

    if (!restored) buildDefaultLayout(api, panelsRef.current);

    saveLayout(api.toJSON());
    api.onDidLayoutChange(() => saveLayout(api.toJSON()));
  }

  return (
    <PanelContentContext.Provider value={content}>
      <DockviewReact
        components={COMPONENTS}
        onReady={onReady}
        theme={themeLight}
        defaultRenderer="always"
        className="h-full w-full"
      />
    </PanelContentContext.Provider>
  );
}

/**
 * Default arrangement: chat on the left, video upper right, and the remaining
 * sections grouped as tabs below the video.
 */
function buildDefaultLayout(api: DockviewApi, panels: PanelSpec[]) {
  const [first, second, ...rest] = panels;
  if (!first) return;

  api.addPanel({
    id: first.id,
    component: "panel",
    title: first.title,
  });

  if (second) {
    api.addPanel({
      id: second.id,
      component: "panel",
      title: second.title,
      position: { referencePanel: first.id, direction: "right" },
    });
  }

  rest.forEach((panel, index) => {
    api.addPanel({
      id: panel.id,
      component: "panel",
      title: panel.title,
      position: second
        ? {
            referencePanel: index === 0 ? second.id : rest[0].id,
            direction: index === 0 ? "below" : "within",
          }
        : { referencePanel: first.id, direction: "below" },
    });
  });

  if (rest[0]) api.getPanel(rest[0].id)?.api.setActive();

  const width = api.width;
  const height = api.height;
  if (width > 0) {
    api.getPanel(first.id)?.api.setSize({ width: Math.round(width * 0.34) });
  }
  if (second && height > 0) {
    api.getPanel(second.id)?.api.setSize({ height: Math.round(height * 0.5) });
  }
}

function readPanels(children: ReactNode): PanelSpec[] {
  const panels: PanelSpec[] = [];

  for (const child of Children.toArray(children)) {
    if (!isValidElement(child) || child.type !== DockPanel) continue;
    const props = child.props as DockPanelProps;
    panels.push({ id: props.id, title: props.title, node: child });
  }

  return panels;
}
