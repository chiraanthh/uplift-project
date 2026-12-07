import { homedir } from "node:os";
import { join } from "node:path";
import { defineConfig } from "@playwright/test";

// Reuses the Chromium that Python's playwright==1.58.0 already downloaded (same browser build as
// @playwright/test 1.58.0), so no second browser download. Override with PW_CHROMIUM=<path>.
const chromium =
  process.env.PW_CHROMIUM ??
  join(homedir(), "Library/Caches/ms-playwright/chromium-1243/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing");

export default defineConfig({
  testDir: "tests/e2e",
  timeout: 90_000,
  workers: 1,
  reporter: [["list"]],
  use: {
    baseURL: "http://localhost:3000", // must be localhost: the API allows only this origin
    viewport: { width: 1440, height: 900 },
    acceptDownloads: true,
    launchOptions: { executablePath: chromium },
  },
  // Started only if not already running (scripts/dev.sh); otherwise reused.
  webServer: [
    {
      command: "cd .. && .venv/bin/python -m uvicorn api.main:app --port 8000",
      url: "http://localhost:8000/health",
      reuseExistingServer: true,
      timeout: 120_000,
    },
    {
      command: "npm run build && npm run start",
      url: "http://localhost:3000",
      reuseExistingServer: true,
      timeout: 240_000,
    },
  ],
});
