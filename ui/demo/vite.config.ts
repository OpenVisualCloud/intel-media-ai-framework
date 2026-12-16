// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig, loadEnv, type ProxyOptions } from "vite";
import { demoAuthPlugin } from "./vite-demo-auth.ts";
import { demoServerPlugin } from "./vite-demo-server.ts";

// https://vite.dev/config/
export default defineConfig(({ mode }) => {
  // The '' prefix also takes process.env, so a container env_file works too.
  const env = loadEnv(mode, process.cwd(), "");
  const target = env.LANGFLOW_URL || "http://127.0.0.1:7860";
  const flowId = env.LANGFLOW_FLOW_ID ?? "";

  // The browser may pick another flow with ?flow=<ID or endpoint name>; the pattern keeps it to one path segment.
  const routeFlow = (path: string) => {
    const url = new URL(path, "http://proxy");
    const picked = url.searchParams.get("flow") ?? "";
    url.searchParams.delete("flow");
    return { flow: /^[\w-]{1,100}$/.test(picked) ? picked : flowId, query: url.search };
  };

  // The API key is injected here so it never reaches browser code.
  const langflow = (rewrite: (path: string) => string): ProxyOptions => ({
    target,
    changeOrigin: true,
    rewrite,
    headers: env.LANGFLOW_API_KEY ? { "x-api-key": env.LANGFLOW_API_KEY } : undefined,
  });

  return {
    plugins: [
      // First, so every route below needs a session.
      demoAuthPlugin(env.IMF_DEMO_PASSWORD),
      react(),
      tailwindcss(),
      demoServerPlugin({
        workspaceDir: env.WORKSPACE_DIR || "../../mcp-servers/media-processing/.workspace",
        tenant: env.DEMO_TENANT || "local",
        // Unset fields fall back to the standard PG* variables.
        database: {
          host: env.PGHOST || "127.0.0.1",
          port: Number(env.PGPORT || 5432),
          database: env.PGDATABASE || "agentdb",
          user: env.PGUSER || "agentuser",
          password: env.PGPASSWORD,
        },
        liteLlmUrl: env.LITELLM_URL || "http://127.0.0.1:4000",
        liteLlmApiKey: env.LITELLM_API_KEY ?? "",
        searchMcpUrl: env.SEARCH_MCP_URL || "http://127.0.0.1:8000/mcp",
      }),
    ],
    server: {
      proxy: {
        // Read-only flow definition, used to label component outputs.
        "/langflow/flow": langflow((path) => `/api/v1/flows/${routeFlow(path).flow}`),
        "/langflow/run": langflow((path) => {
          const { flow, query } = routeFlow(path);
          return `/api/v1/run/${flow}${query}`;
        }),
        // Read-only execution traces: both the list and one trace's span tree.
        "/langflow/traces": langflow((path) => path.replace("/langflow/traces", "/api/v1/monitor/traces")),
      },
    },
  };
});
