import { defineConfig } from "@playwright/test";

// One smoke test against a running stack (API + dashboard), so it is run by hand, not in CI:
//   make serve; make seed; make dashboard; cd dashboard && npm run e2e
// E2E_BASE_URL points it elsewhere; PW_CHANNEL=chrome uses the installed Chrome
// instead of a downloaded Playwright browser.
export default defineConfig({
  testDir: "./e2e",
  timeout: 30_000,
  retries: 0,
  reporter: "list",
  use: {
    baseURL: process.env.E2E_BASE_URL ?? "http://localhost:3000",
    channel: process.env.PW_CHANNEL || undefined,
    viewport: { width: 1440, height: 1000 },
    trace: "retain-on-failure",
  },
});
