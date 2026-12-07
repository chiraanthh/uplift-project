// 50,000 customers: upload time, and how long a budget-slider step takes to update the KPIs in the browser.
// Results go to ../reports/product_perf.json and the test log.
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import { expect, test } from "@playwright/test";

const API = "http://localhost:8000";
const N = 50_000;

test("50k rows: upload under 10 s, slider updates KPIs quickly", async ({ page, request }) => {
  test.setTimeout(180_000);
  const pool = (await (await request.get(`${API}/sample?n=8539`)).json()).customers as Record<string, unknown>[];
  const cols = ["id", "recency", "history", "mens", "womens", "newbie", "zip_code", "channel"];
  const lines = [cols.join(",")];
  for (let i = 0; i < N; i++) {
    const c = pool[i % pool.length];
    lines.push([`X${i}`, ...cols.slice(1).map((k) => c[k])].join(","));
  }
  const csv = Buffer.from(lines.join("\n"));

  await page.goto("/plan");
  await expect(page.getByTestId("load-sample")).toBeEnabled();
  const respP = page.waitForResponse((r) => r.url().endsWith("/score/csv"), { timeout: 60_000 });
  const t0 = Date.now();
  await page.getByTestId("file-input").setInputFiles({ name: "c50k.csv", mimeType: "text/csv", buffer: csv });
  const resp = await respP;
  const apiMs = Date.now() - t0;
  const bytes = (await resp.body()).length;
  await expect(page.getByTestId("plan-summary")).toBeVisible({ timeout: 60_000 });
  const readyMs = Date.now() - t0;
  await expect(page.getByTestId("kpi-contacts")).toHaveText("10,000");

  const latencies: number[] = await page.evaluate(async () => {
    const kpi = document.querySelector('[data-testid="kpi-contacts"]')!;
    const thumb = document.querySelector('[data-testid="budget-slider"] [role="slider"]') as HTMLElement;
    thumb.focus();
    const out: number[] = [];
    for (let i = 0; i < 15; i++) {
      const before = kpi.textContent;
      const t = performance.now();
      await new Promise<void>((resolve) => {
        const mo = new MutationObserver(() => {
          if (kpi.textContent !== before) { mo.disconnect(); resolve(); }
        });
        mo.observe(kpi, { subtree: true, childList: true, characterData: true });
        thumb.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true }));
      });
      await new Promise((r) => requestAnimationFrame(() => r(null)));   // until the next frame is painted
      out.push(performance.now() - t);
    }
    return out;
  });
  const sorted = [...latencies].sort((a, b) => a - b);
  const result = {
    rows: N, upload_to_response_ms: apiMs, upload_to_page_ready_ms: readyMs, response_bytes: bytes,
    slider_step_ms: { median: sorted[Math.floor(sorted.length / 2)], max: sorted[sorted.length - 1], samples: latencies.map((x) => Math.round(x * 10) / 10) },
    measured_at: new Date().toISOString(),
  };
  console.log(JSON.stringify(result, null, 1));
  writeFileSync(join(__dirname, "..", "..", "..", "reports", "product_perf.json"), JSON.stringify(result, null, 2) + "\n");
  expect(apiMs).toBeLessThan(10_000);
  expect(bytes).toBeLessThan(10_000_000);
  await expect(page.getByTestId("kpi-contacts")).toHaveText("17,500");
});
