import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// /api -> FastAPI (uvicorn on :8010, override with API_PORT). /data is served from public/data (symlink to ../data),
// so the dashboard still works with the backend switched off.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  // /ml-web (MODIS, street-level layers and vector tiles from ml/outputs/web) is also served by the backend
  server: { port: 5173, proxy: { "/api": `http://localhost:${process.env.API_PORT ?? 8010}`, "/ml-web": `http://localhost:${process.env.API_PORT ?? 8010}`, "/basemap": `http://localhost:${process.env.API_PORT ?? 8010}` } },
});
