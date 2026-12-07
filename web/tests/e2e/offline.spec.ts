// Offline demo: every page must work with no internet. All requests that are not to localhost are blocked
// and recorded; the test fails if any page even tried to reach the internet (fonts, CDNs, analytics).
// Blocking by host, not `offline: true`: checked on 2026-11-02 that `offline: true` also fails localhost
// (net::ERR_INTERNET_DISCONNECTED on http://localhost:3000/), which would hide the app itself.
import { expect, test } from "@playwright/test";

const local = (url: string) => /^(https?:\/\/(localhost|127\.0\.0\.1)(:\d+)?\/|data:|blob:|about:)/.test(url);

test("all pages and /docs work with the internet blocked", async ({ page }) => {
  const external: string[] = [];
  await page.context().route("**/*", (route) => {
    const url = route.request().url();
    if (local(url)) return route.continue();
    external.push(url);
    return route.abort("internetdisconnected");
  });
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));

  await page.goto("/");
  await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
  const font = await page.evaluate(() => getComputedStyle(document.body).fontFamily);
  expect(font).toContain("Mukta");
  await page.evaluate(() => document.fonts.ready);
  expect(await page.evaluate(() => [...document.fonts].some((f) => f.family.includes("Mukta") && f.status === "loaded"))).toBe(true);

  await page.goto("/plan?sample=1");
  await expect(page.getByTestId("plan-summary")).toBeVisible({ timeout: 30_000 });
  await expect(page.getByTestId("measured-card")).toBeVisible();
  await page.goto("/customer");
  await expect(page.getByTestId("persona-label")).toBeVisible({ timeout: 30_000 });
  await page.goto("/about");
  await expect(page.getByTestId("evidence-calibration")).toBeVisible();

  await page.goto("http://localhost:8000/docs");
  await expect(page.locator(".opblock-summary-path", { hasText: "/score/csv" })).toBeVisible({ timeout: 30_000 });
  await expect(page.locator(".opblock-summary-path", { hasText: "/reasons" })).toBeVisible();

  // the "See the evidence" link: the Streamlit story page (scripts/dev.sh turns its usage stats off)
  await page.goto("http://localhost:8501/story");
  await expect(page.getByText("Step 1 of 5")).toBeVisible({ timeout: 60_000 });

  expect(external, `external requests: ${external.join(", ")}`).toEqual([]);
  expect(errors).toEqual([]);
});
