// Screenshots of every web page into reports/screenshots/web/ (run: npx playwright test screenshots).
import { join } from "node:path";
import { expect, test, type Page } from "@playwright/test";

const OUT = join(__dirname, "..", "..", "..", "reports", "screenshots", "web");
const shot = (page: Page, name: string) => page.screenshot({ path: join(OUT, `${name}.png`), fullPage: true });

test.describe.configure({ mode: "serial" });

test("landing", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
  await shot(page, "01_landing");
});

test("plan: empty, sample, reasons, laptop width", async ({ page }) => {
  await page.goto("/plan");
  await expect(page.getByTestId("empty-state")).toBeVisible({ timeout: 30_000 });
  await shot(page, "02_plan_empty");
  await page.getByTestId("load-sample").click();
  await expect(page.getByTestId("plan-summary")).toBeVisible({ timeout: 30_000 });
  await page.getByTestId("table-row").nth(1).click();
  await page.evaluate(() => window.scrollTo(0, 0));
  await shot(page, "03_plan_sample");
  await page.getByTestId("row-detail").scrollIntoViewIfNeeded();
  await page.screenshot({ path: join(OUT, "04_plan_row_reasons.png") });
  await page.setViewportSize({ width: 1280, height: 800 });
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({ path: join(OUT, "05_plan_laptop_1280.png") });
});

test("plan: bad CSV", async ({ page }) => {
  await page.goto("/plan");
  const csv = [
    "id,recency,history,mens,womens,newbie,zip_code,channel",
    "A1,3,250,0,1,0,Urban,Web",
    "B1,2.5,-3,yes,1,0,Metro,Web",
    "B2,4,120,0,0,0,Suburban,Phone",
    "B3,,90,1,0,1,Rural,Email",
    "A1,3,250,0,1,0,Urban,Web",
  ].join("\n");
  await page.getByTestId("file-input").setInputFiles({ name: "customers.csv", mimeType: "text/csv", buffer: Buffer.from(csv) });
  await expect(page.getByTestId("validation")).toContainText("rejected", { timeout: 30_000 });
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({ path: join(OUT, "06_plan_bad_csv.png") });
});

test("customer", async ({ page }) => {
  await page.goto("/customer");
  await expect(page.getByTestId("persona-label")).toBeVisible({ timeout: 30_000 });
  await shot(page, "07_customer");
  await page.getByTestId("field-recency").fill("1");
  await page.getByTestId("field-history").fill("4200");
  await expect(page.getByTestId("oor")).toBeVisible();
  await shot(page, "08_customer_out_of_range");
});

test("about", async ({ page }) => {
  await page.goto("/about");
  await expect(page.getByTestId("evidence-seeds")).toBeVisible({ timeout: 30_000 });
  await shot(page, "09_about");
});

test("api down", async ({ page }) => {
  await page.route("http://localhost:8000/**", (r) => r.abort());
  await page.goto("/plan");
  await expect(page.getByTestId("api-down")).toBeVisible();
  await shot(page, "10_api_down");
});
