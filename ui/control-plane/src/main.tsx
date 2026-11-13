import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "./index.css";
import { loadRuntimeConfig } from "./config/runtimeConfig";
import { ConfigurationError } from "./app/ConfigurationError";

const root = createRoot(document.getElementById("root")!);

// The app is imported only after configuration is resolved, because service
// providers are composed at module evaluation time and read the config then.
loadRuntimeConfig()
  .then(async () => {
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
