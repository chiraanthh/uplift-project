import { readFileSync } from "node:fs";
import { expect, test } from "@playwright/test";

const API = "http://localhost:8000";

test("landing → sample → move budget → KPIs change → download list with the right row count", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
  await expect(page.getByTestId("disclaimer")).toContainText("Model estimates.");
  await page.getByRole("link", { name: "Try with sample data" }).click();

  await expect(page.getByTestId("plan-summary")).toBeVisible({ timeout: 30_000 });
  await expect(page.getByTestId("validation")).toContainText("Scored");
  await expect(page.getByTestId("sample-label")).toContainText("Demo customers from the experiment; scores slightly optimistic.");

  // ₹5 default: measured best = e-mail everyone; the model's best budget is within 10 points of it (or explained)
  await expect(page.getByTestId("measured-send_to_all")).toContainText("(best)");
  await expect(page.getByTestId("gap-note")).toBeVisible();
  const best5 = Number((await page.getByTestId("use-best").innerText()).match(/\((\d+)%\)/)![1]);
  const gap5 = await page.getByTestId("gap-note").innerText();
  expect(best5 >= 90 || /points/.test(gap5)).toBe(true);
  // ₹26: targeting wins, measured and modelled
  await page.getByTestId("cost-input").fill("26");
  await expect(page.getByTestId("measured-uplift")).toContainText("(best)");
  const best26 = Number((await page.getByTestId("use-best").innerText()).match(/\((\d+)%\)/)![1]);
  expect(best26).toBeLessThan(90);
  await page.getByTestId("cost-input").fill("5");
  const contacts0 = await page.getByTestId("kpi-contacts").innerText();
  const profit0 = await page.getByTestId("kpi-profit").innerText();

  // keyboard on the budget slider: 10 steps of 1 %
  const thumb = page.getByTestId("budget-slider").getByRole("slider");
  await thumb.focus();
  for (let i = 0; i < 10; i++) await page.keyboard.press("ArrowRight");
  await expect(page.getByTestId("kpi-contacts")).not.toHaveText(contacts0);
  await expect(page.getByTestId("kpi-profit")).not.toHaveText(profit0);
  await expect(page.getByTestId("budget-pct")).toHaveText("30%");

  // exact count, then a cost change: KPIs re-price instantly
  await page.getByTestId("budget-count").fill("37");
  await expect(page.getByTestId("kpi-contacts")).toHaveText("37");
  const profit37 = await page.getByTestId("kpi-profit").innerText();
  await page.getByTestId("cost-input").fill("20");
  await expect(page.getByTestId("kpi-profit")).not.toHaveText(profit37);

  const [dl] = await Promise.all([page.waitForEvent("download"), page.getByTestId("download-targets").click()]);
  expect(dl.suggestedFilename()).toBe("email_list_37_customers.csv");
  const lines = readFileSync((await dl.path())!, "utf8").trim().split("\n");
  expect(lines[0].startsWith("rank,id,persona,action,uplift_calibrated_pp,uplift_raw_pp")).toBe(true);
  expect(lines.length - 1).toBe(37);

  // a row expands to its reasons
  await page.getByTestId("table-row").first().click();
  await expect(page.getByTestId("row-detail")).toContainText("e-mail effect");
  await expect(page.getByTestId("row-reasons").locator("li")).toHaveCount(3);
});

test("bad CSV → row-level errors, good rows still scored, rejected rows downloadable", async ({ page }) => {
  await page.goto("/plan");
  const csv = [
    "id,recency,history,mens,womens,newbie,zip_code,channel,notes",
    "A1,3,250,0,1,0,Urban,Web,ok",
    "B1,2.5,-3,yes,1,0,Metro,Web,bad",
    "B2,4,120,0,1,0,Suburban,Phone,alias",
    "A1,3,250,0,1,0,Urban,Web,dup",
  ].join("\n");
  await page.getByTestId("file-input").setInputFiles({ name: "customers.csv", mimeType: "text/csv", buffer: Buffer.from(csv) });
  const v = page.getByTestId("validation");
  await expect(v).toContainText("Scored 2 of 4 customers", { timeout: 30_000 });
  await expect(v).toContainText("recency must be a whole number");
  await expect(v).toContainText("zip_code 'Metro' is not one of");
  await expect(v).toContainText("appears more than once");
  await expect(v).toContainText("Ignored columns not used by the model: notes");
  const [dl] = await Promise.all([page.waitForEvent("download"), page.getByTestId("download-bad-rows").click()]);
  const lines = readFileSync((await dl.path())!, "utf8").trim().split("\n");
  expect(lines.length - 1).toBe(2);
  await expect(page.getByTestId("plan-summary")).toBeVisible();

  // a file the model cannot use at all: clear message, no crash
  await page.getByTestId("start-over").click();
  await page.getByTestId("file-input").setInputFiles({ name: "wrong.csv", mimeType: "text/csv", buffer: Buffer.from("name,email\nx,y\n") });
  await expect(page.getByTestId("validation")).toContainText("Missing required columns");
});

test("/customer: form scores live and shows a persona label", async ({ page }) => {
  await page.goto("/customer");
  const label = page.getByTestId("persona-label");
  await expect(label).toBeVisible({ timeout: 30_000 });
  await expect(page.getByTestId("reasons").locator("li")).toHaveCount(3);
  const before = await page.getByTestId("gauge").getAttribute("aria-label");
  await page.getByTestId("field-history").fill("1500");
  await expect(page.getByTestId("gauge")).not.toHaveAttribute("aria-label", before!);
  await page.getByTestId("field-recency").fill("2.5");
  await expect(page.getByText("recency must be a whole number")).toBeVisible();
  await page.getByTestId("field-recency").fill("20");
  await expect(page.getByTestId("oor")).toContainText("months since last purchase");
});

test("API down → banner with retry; retry recovers", async ({ page }) => {
  await page.route(`${API}/**`, (r) => r.abort());
  await page.goto("/plan");
  const banner = page.getByTestId("api-down");
  await expect(banner).toContainText("The planning service is not running");
  await expect(page.getByTestId("down-empty")).toBeVisible();
  await page.unroute(`${API}/**`);
  await banner.getByRole("button", { name: "Retry" }).click();
  await expect(banner).toBeHidden();
  await expect(page.getByTestId("load-sample")).toBeEnabled();
});

test("rows beyond the top 500 load their reasons on expand (POST /reasons)", async ({ page, request }) => {
  const sample = await (await request.get(`${API}/sample?n=700`)).json();
  const cols = ["id", "recency", "history", "mens", "womens", "newbie", "zip_code", "channel"];
  const csv = [cols.join(","), ...sample.customers.map((c: Record<string, unknown>) => cols.map((k) => c[k]).join(","))].join("\n");
  await page.goto("/plan");
  await page.getByTestId("file-input").setInputFiles({ name: "c700.csv", mimeType: "text/csv", buffer: Buffer.from(csv) });
  await expect(page.getByTestId("plan-summary")).toBeVisible({ timeout: 30_000 });
  await page.getByRole("combobox", { name: "Sort by" }).click();
  await page.getByRole("option", { name: "Visits anyway (baseline)" }).click();
  const rows = page.getByTestId("table-row");
  let target = -1;
  for (let i = 0; i < 20; i++) {
    const rank = Number((await rows.nth(i).locator("td").nth(1).innerText()).replace(/,/g, ""));
    if (rank > 500) { target = i; break; }
  }
  expect(target).toBeGreaterThanOrEqual(0);
  const call = page.waitForRequest((r) => r.url().endsWith("/reasons") && r.method() === "POST");
  await rows.nth(target).click();
  await call;
  await expect(page.getByTestId("row-reasons").locator("li")).toHaveCount(3);
});
