import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    proxy: Object.fromEntries(
      ["/api", "/docs", "/openapi.json"].map((p) => [p, process.env.VIC_API ?? "http://localhost:8000"]),
    ),
  },
});
