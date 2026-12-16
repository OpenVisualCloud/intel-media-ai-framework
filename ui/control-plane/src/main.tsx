// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "./index.css";
import { loadRuntimeConfig } from "./config/runtimeConfig";
import { ConfigurationError } from "./app/ConfigurationError";
import { LoginPage } from "./app/LoginPage";

const root = createRoot(document.getElementById("root")!);

const basePath = import.meta.env.BASE_URL.replace(/\/+$/, "");

// config.json and every proxy call need a session: sign in first.
fetch(`${basePath}/api/session`, { cache: "no-store" })
  .then(async (session) => {
    if (session.status === 401) return root.render(<LoginPage basePath={basePath} />);
    // The app is imported only after configuration is resolved, because service
    // providers are composed at module evaluation time and read the config then.
    await loadRuntimeConfig();
    const { default: App } = await import("./app/App");
    root.render(
      <StrictMode>
        <App />
      </StrictMode>,
    );
  })
  .catch((cause: unknown) => {
    root.render(<ConfigurationError message={cause instanceof Error ? cause.message : String(cause)} />);
  });
