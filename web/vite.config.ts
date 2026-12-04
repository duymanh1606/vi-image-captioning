import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// Dev: http://localhost:5173, /api chuyển sang backend :8000 (docs/PLAN_C_api.md mục 5.6).
// Build: web/dist, backend phục vụ cùng origin tại http://localhost:8000/.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    proxy: Object.fromEntries(
      ["/api", "/docs", "/openapi.json"].map((p) => [p, process.env.VIC_API ?? "http://localhost:8000"]),
    ),
  },
});
