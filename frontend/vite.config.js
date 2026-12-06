import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    proxy: {
      "/api/v1/copilot": {
        target: "http://127.0.0.1:8005",
        changeOrigin: true,
      },
      "/api/v1/triage-validation": {
        target: "http://127.0.0.1:8005",
        changeOrigin: true,
      },
      "/m5-health": {
        target: "http://127.0.0.1:8005",
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/m5-health/, "/health"),
      },
      "/api": {
        target: "http://127.0.0.1:8004",
        changeOrigin: true,
      },
      "/health": {
        target: "http://127.0.0.1:8004",
        changeOrigin: true,
      },
      "/execute-co-sim": {
        target: "http://127.0.0.1:8004",
        changeOrigin: true,
      },
      "/ws": {
        target: "ws://127.0.0.1:8004",
        ws: true,
        changeOrigin: true,
      },
    },
  },
});
