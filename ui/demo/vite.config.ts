import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig, loadEnv, type ProxyOptions } from "vite";
import { demoServerPlugin } from "./vite-demo-server.ts";

// https://vite.dev/config/
export default defineConfig(({ mode }) => {
  // The '' prefix also takes process.env, so a container env_file works too.
  const env = loadEnv(mode, process.cwd(), "");
  const target = env.LANGFLOW_URL || "http://127.0.0.1:7860";
  const flowId = env.LANGFLOW_FLOW_ID ?? "";

  // The API key and flow ID are injected here so they never reach browser code.
  const langflow = (rewrite: (path: string) => string): ProxyOptions => ({
    target,
    changeOrigin: true,
    rewrite,
    headers: env.LANGFLOW_API_KEY ? { "x-api-key": env.LANGFLOW_API_KEY } : undefined,
  });

  return {
    plugins: [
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
      }),
    ],
    server: {
      proxy: {
        // Read-only flow definition, used to label component outputs.
        "/langflow/flow": langflow(() => `/api/v1/flows/${flowId}`),
        "/langflow/run": langflow((path) => {
          const query = path.includes("?") ? path.slice(path.indexOf("?")) : "";
          return `/api/v1/run/${flowId}${query === "?" ? "" : query}`;
        }),
        // Read-only execution traces: both the list and one trace's span tree.
        "/langflow/traces": langflow((path) => path.replace("/langflow/traces", "/api/v1/monitor/traces")),
      },
    },
  };
});
