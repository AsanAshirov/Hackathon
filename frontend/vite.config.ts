import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// /api -> FastAPI (uvicorn on :8010, override with API_PORT). /data is served from public/data (symlink to ../data),
// so the dashboard still works with the backend switched off.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: { port: 5173, proxy: { "/api": `http://localhost:${process.env.API_PORT ?? 8010}` } },
});
