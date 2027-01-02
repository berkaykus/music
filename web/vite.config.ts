import react from "@vitejs/plugin-react";
import { defineConfig, loadEnv } from "vite";

/** Online, `/api` is the website's own (site/scripts/dev-server.ts); the engine is called directly. */
const SITE_TARGET = process.env.STEMLAB_SITE ?? "http://localhost:5180";
const API_TARGET = process.env.STEMLAB_API ?? "http://127.0.0.1:8000";

export default defineConfig(async ({ mode }) => {
  // Two builds from one source: the local program (dist) and the website (dist-online).
  const online = loadEnv(mode, import.meta.dirname, "VITE_").VITE_STEMLAB_MODE === "online";
  const mock = mode === "mock";
  // The mock is imported only here, on demand, so it can never reach the bundle.
  const plugins = [react()];
  if (mock) {
    const { mockApi } = await import("./mock/plugin.ts");
    plugins.push(mockApi() as never);
  }
  return {
    plugins,
    define: { __ONLINE__: JSON.stringify(online) },
    build: {
      outDir: online ? "dist-online" : "dist",
      target: "es2022",
      chunkSizeWarningLimit: 1800, // the score renderer, loaded only when a score is shown
      rolldownOptions: { output: { comments: { legal: true } } },
    },
    server: mock ? {} : { proxy: { "/api": online ? SITE_TARGET : API_TARGET } },
  };
});
