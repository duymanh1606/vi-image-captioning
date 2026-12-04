import { defineConfig, devices } from "@playwright/test";

// Đầu-cuối: backend thật trên DB giả (encoder hash, 12 ảnh, tests/api/fixture_data.py) phục vụ web/dist.
// Chạy: npm run build && npm run e2e
const PORT = 8765;

export default defineConfig({
  testDir: "tests/e2e",
  fullyParallel: false,
  workers: 1,
  reporter: "list",
  use: { baseURL: `http://127.0.0.1:${PORT}`, trace: "retain-on-failure" },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"] } }],
  webServer: {
    command: `${process.env.VIC_PYTHON ?? "python"} -m tests.api.fixture_data serve --port ${PORT} --web web/dist`,
    cwd: "..",
    url: `http://127.0.0.1:${PORT}/api/ready`,
    timeout: 120_000,
    reuseExistingServer: !process.env.CI,
  },
});
