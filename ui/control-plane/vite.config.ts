// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { createProxyConfig, imfServingPlugin } from "./vite.proxy.ts";

// IMF_* values are read on the server only. They are never compiled into the
// bundle; the browser receives the allowlisted subset through /config.json.
//
// The base path is the one genuinely build-time setting. With client-side
// routing, the serving layer must fall back to index.html for unknown paths.
export default defineConfig(({ mode }) => {
  const root = process.cwd();
  const env = loadEnv(mode, root, ["IMF_", "KUBECONFIG"]);
  const base = process.env.VITE_APP_BASE_PATH ?? "/";
  const proxy = createProxyConfig(env, base);

  return {
    base,
    plugins: [react(), tailwindcss(), imfServingPlugin(env, base, root, proxy)],
    // Loopback only: the proxy holds the gateway key and cluster credentials
    // and serve plain HTTP. Expose deliberately with `npm run dev -- --host`.
    server: { host: "127.0.0.1", port: 5174, strictPort: true, proxy },
    preview: { host: "127.0.0.1", port: 4173, proxy },
  };
});
