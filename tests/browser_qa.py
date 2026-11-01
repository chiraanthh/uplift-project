"""Browser QA against the RUNNING app (not collected by pytest: needs a live server).

Run:  streamlit run app/streamlit_app.py      (in another terminal; port 8501)
      python tests/browser_qa.py               [--base http://localhost:8501] [--browser <chromium executable>]

For every route (and /story?step=1..5): load the URL in headless Chromium, wait for Streamlit to finish,
fail on any exception box, and save a full-page screenshot to reports/screenshots/ (demo backups).
Also, through the app itself:
  * story Next button moves to ?step=2, and hovering a jargon tooltip shows its glossary text,
  * analyst persona page: upload a CSV of customers, check the scored table, download the scored CSV,
  * analyst planner: click the target-list download and read the file.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import pandas as pd
from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "screenshots"
DEFAULT_BROWSER = (Path.home() / "Library/Caches/ms-playwright/chromium-1243/chrome-mac-arm64/"
                   "Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing")
ROUTES = [("", "00_landing")] + [(f"story?step={i}", f"0{i}_story_step{i}") for i in range(1, 6)] + [
    ("story-persona", "06_story_persona"), ("glossary", "07_glossary"),
    ("analyst-explorer", "08_analyst_explorer"), ("analyst-comparison", "09_analyst_comparison"),
    ("analyst-planner", "10_analyst_planner"), ("analyst-persona", "11_analyst_persona"),
    ("analyst-segments", "12_analyst_segments")]


def settle(page: Page, extra_ms: int = 2500) -> None:
    """Wait until Streamlit has rendered and stopped running, then give plotly time to draw."""
    page.wait_for_selector('[data-testid="stAppViewContainer"]', timeout=60_000)
    page.wait_for_timeout(1500)
    page.wait_for_function(
        "() => !document.querySelector('[data-testid=\"stStatusWidget\"]') || "
        "!document.querySelector('[data-testid=\"stStatusWidget\"]').innerText.includes('Running')", timeout=120_000)
    page.wait_for_timeout(extra_ms)


def fit_to_content(page: Page) -> None:
    """Resize the viewport to the page's content height: Streamlit scrolls inside its own container, so a
    full-page screenshot only ever shows the viewport. Short pages get no blank tail, long ones are not clipped."""
    h = page.evaluate("() => { const m = document.querySelector('[data-testid=\"stMainBlockContainer\"]');"
                      " return m ? Math.ceil(m.getBoundingClientRect().bottom + 60) : 900; }")
    page.set_viewport_size({"width": 1440, "height": max(700, min(int(h), 8000))})
    page.wait_for_timeout(1500)                    # plotly re-lays out after the resize


def check(page: Page, name: str) -> str:
    errors = page.locator('[data-testid="stException"]').count()
    text = page.inner_text("body")
    if errors or "Traceback" in text:
        raise AssertionError(f"{name}: exception on page")
    h1 = page.locator("h1").first.inner_text() if page.locator("h1").count() else page.locator("h2").first.inner_text()
    return h1.strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8501")
    ap.add_argument("--browser", default=str(DEFAULT_BROWSER))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="uplift_qa_"))
    failures = 0
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=args.browser, headless=True)
        ctx = browser.new_context(viewport={"width": 1440, "height": 900}, accept_downloads=True)
        page = ctx.new_page()

        # 1. every route by URL + screenshot
        for route, name in ROUTES:
            try:
                page.goto(f"{args.base}/{route}", wait_until="domcontentloaded")
                settle(page)
                h1 = check(page, name)
                fit_to_content(page)
                page.screenshot(path=str(OUT / f"{name}.png"), full_page=True)
                page.set_viewport_size({"width": 1440, "height": 900})
                print(f"OK   /{route:<20} title: {h1[:70]}")
            except Exception as e:  # noqa: BLE001 - report every route, then fail at the end
                failures += 1
                print(f"FAIL /{route:<20} {e}")

        # 2. story: the Next button updates the URL
        page.goto(f"{args.base}/story?step=1", wait_until="domcontentloaded")
        settle(page, 1000)
        page.get_by_role("button", name="Next →").click()
        settle(page, 1000)
        ok = "step=2" in page.url and "Step 2 of 5" in page.inner_text("h1")
        failures += not ok
        print(f"{'OK  ' if ok else 'FAIL'} story Next button -> {page.url}")

        # 2b. story: hovering a jargon tooltip shows the glossary text
        sys.path.insert(0, str(ROOT))
        from app.components.plain import TERMS
        page.goto(f"{args.base}/story?step=1", wait_until="domcontentloaded")
        settle(page, 1000)
        page.locator('[data-testid="stTooltipIcon"]').first.hover()
        tip = page.locator('[data-testid="stTooltipContent"]').first
        tip.wait_for(state="visible", timeout=10_000)
        ok = TERMS["Uplift"].replace("*", "")[:40] in tip.inner_text()
        failures += not ok
        print(f"{'OK  ' if ok else 'FAIL'} story tooltip on hover: {tip.inner_text()[:80]!r}")
        page.screenshot(path=str(OUT / "14_story_tooltip.png"))

        # 3. analyst persona: CSV upload through the app, scored table, scored-CSV download
        upload = tmp / "customers.csv"
        pd.DataFrame([
            {"recency": 2, "history": 600, "mens": 0, "womens": 1, "newbie": 1, "zip_code": "Surburban", "channel": "Web"},
            {"recency": 10, "history": 50, "mens": 1, "womens": 0, "newbie": 0, "zip_code": "Rural", "channel": "Phone"},
            {"recency": 5, "history": 250, "mens": 1, "womens": 1, "newbie": 0, "zip_code": "Urban", "channel": "Multichannel"},
        ]).to_csv(upload, index=False)
        page.goto(f"{args.base}/analyst-persona", wait_until="domcontentloaded")
        settle(page, 1000)
        page.set_input_files('[data-testid="stFileUploaderDropzoneInput"]', str(upload))
        settle(page, 2500)
        fit_to_content(page)
        page.screenshot(path=str(OUT / "13_analyst_persona_csv_upload.png"), full_page=True)
        with page.expect_download() as dl:
            page.get_by_role("button", name="Download scored CSV").click()
        scored = pd.read_csv(dl.value.path())
        ok = len(scored) == 3 and {"label", "uplift_pp", "reasons"} <= set(scored.columns)
        failures += not ok
        print(f"{'OK  ' if ok else 'FAIL'} persona CSV upload via app: {len(scored)} rows scored")
        print(scored[["womens", "mens", "recency", "uplift_pp", "label"]].round(2).to_string(index=False))

        # 4. analyst planner: download the target list through the app button
        page.goto(f"{args.base}/analyst-planner", wait_until="domcontentloaded")
        settle(page, 1500)
        with page.expect_download() as dl:
            page.get_by_role("button", name="Download top 20% customers (seed-42 test set) as CSV").click()
        targets = pd.read_csv(dl.value.path())
        ok = len(targets) > 0 and targets["rank"].is_monotonic_increasing and (targets.strategy == "slearner").all()
        failures += not ok
        print(f"{'OK  ' if ok else 'FAIL'} planner target list via app: {len(targets):,} rows "
              f"({dl.value.suggested_filename})")
        print(targets.head().to_string(index=False))
        browser.close()
    print(f"\nScreenshots in {OUT.relative_to(ROOT)}: {len(list(OUT.glob('*.png')))} files. Failures: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
