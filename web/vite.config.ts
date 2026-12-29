import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const API_TARGET = process.env.STEMLAB_API ?? "http://127.0.0.1:8000";

export default defineConfig(async ({ mode }) => {
  const mock = mode === "mock";
  // The mock is imported only here, on demand, so it can never reach the bundle.
  const plugins = [react()];
  if (mock) {
    const { mockApi } = await import("./mock/plugin.ts");
    plugins.push(mockApi() as never);
  }
  return {
    plugins,
    build: {
      outDir: "dist",
      target: "es2022",
      chunkSizeWarningLimit: 1800, // the score renderer, loaded only when a score is shown
      rolldownOptions: { output: { comments: { legal: true } } },
    },
    server: mock ? {} : { proxy: { "/api": API_TARGET } },
  };
});
