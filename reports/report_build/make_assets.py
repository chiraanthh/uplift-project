"""Report figures: three SVG diagrams, EDA charts (Plotly HTML -> PNG), and a 30-seed ΔQini forest plot.

Run with the project venv:  .venv/bin/python make_assets.py
"""
from __future__ import annotations

import html
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from playwright.sync_api import sync_playwright

HERE = Path(__file__).parent
A = HERE / "assets"
PROJ = Path("/Users/chiraanths/Desktop/lockin/aiml EL/uplift-project")
CHROME = (Path.home() / "Library/Caches/ms-playwright/chromium-1243/chrome-mac-arm64/"
          "Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing")
NAVY, BLUE, LIGHT, GREY, TEAL, ORANGE = "#1f3864", "#2e74b5", "#d9e2f3", "#f2f2f2", "#007a6c", "#d45a1f"


# ---------------------------------------------------------------- tiny SVG diagram helper
class Diagram:
    def __init__(self, w: int, h: int):
        self.w, self.h, self.parts = w, h, []

    def box(self, x, y, w, h, lines, fill=LIGHT, stroke=BLUE, bold_first=True, size=13, color="#111", r=6):
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="1.4"/>')
        n = len(lines)
        lh = size * 1.3
        y0 = y + h / 2 - (n - 1) * lh / 2 + size * 0.35
        for i, t in enumerate(lines):
            weight = "700" if (i == 0 and bold_first) else "400"
            fs = size if i == 0 else size - 1.5
            self.parts.append(f'<text x="{x + w / 2}" y="{y0 + i * lh}" text-anchor="middle" font-size="{fs}" '
                              f'font-weight="{weight}" fill="{color}">{html.escape(t)}</text>')
        return (x, y, w, h)

    def label(self, x, y, text, size=14, color=NAVY, weight="700", anchor="start"):
        self.parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" '
                          f'text-anchor="{anchor}">{html.escape(text)}</text>')

    def arrow(self, x1, y1, x2, y2, color="#555", dash=False):
        d = ' stroke-dasharray="5 4"' if dash else ""
        self.parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="1.6"{d} '
                          f'marker-end="url(#ah)"/>')

    def band(self, x, y, w, h, fill=GREY):
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" stroke="none"/>')

    def svg(self) -> str:
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
                f'font-family="Calibri, Carlito, Helvetica, Arial, sans-serif">'
                '<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#555"/></marker></defs>'
                f'<rect width="100%" height="100%" fill="white"/>{"".join(self.parts)}</svg>')


def system_diagram() -> str:
    d = Diagram(1100, 640)
    cols = [(20, "1. Data sources"), (250, "2. Offline pipeline (src/)"), (560, "3. Artefacts"), (800, "4. Applications")]
    for x, t in cols:
        d.label(x + 4, 30, t)
    d.band(15, 45, 210, 580); d.band(245, 45, 290, 580); d.band(555, 45, 225, 580); d.band(795, 45, 290, 580)
    a = d.box(30, 90, 180, 110, ["Hillstrom (2008)", "e-mail experiment", "64,000 customers, 3 arms", "visit / conversion / spend"])
    b = d.box(30, 330, 180, 110, ["Criteo Uplift v2.1", "display-ad experiment", "13.98 M rows → 30% sample", "12 anonymised features"])
    steps = [["src.data", "verify, clean, parquet"], ["src.eda", "ATE, SMD balance"], ["src.split", "60/20/20 × 30 seeds"],
             ["src.train", "naive, T, S, CT ×2, CF"], ["src.evaluate", "Qini, corrected t, Holm"],
             ["src.simulate", "₹ profit, crossover"], ["src.explain", "SHAP, segments, personas"],
             ["api.calibration · src.report", "isotonic map, README §5"]]
    y = 62
    prev = None
    for s in steps:
        bx = d.box(270, y, 240, 52, s, fill="white")
        if prev:
            d.arrow(390, prev[1] + prev[3], 390, y)
        prev = bx
        y += 70
    d.arrow(210, 145, 270, 88); d.arrow(210, 385, 270, 88)
    arts = [["models/", "s42–s71 joblib models", "encoders, surrogates"], ["predictions/", "val + test scores (parquet)"],
            ["reports/tables", "CSV / JSON results"], ["reports/figures", "Qini, profit, SHAP, calibration"]]
    y = 80
    for s in arts:
        d.box(575, y, 185, 100, s, fill="white", stroke=NAVY)
        y += 130
    d.arrow(510, 270, 575, 130); d.arrow(510, 340, 575, 260); d.arrow(510, 410, 575, 390); d.arrow(510, 480, 575, 520)
    s1 = d.box(815, 80, 250, 120, ["Streamlit evidence app", ":8501 · story walkthrough", "analyst pages, glossary",
                                    "persona pages"], fill="#e8f1e9", stroke=TEAL)
    s2 = d.box(815, 260, 250, 120, ["FastAPI service", ":8000 · /score /reasons /plan", "/meta /sample /docs",
                                     "api/scoring.py (shared)"], fill="#e8f1e9", stroke=TEAL)
    s3 = d.box(815, 440, 250, 120, ["Next.js product UI", ":3000 · /plan /customer /about", "lib/plan.ts (parity-tested)",
                                     "marketer downloads e-mail list"], fill="#e8f1e9", stroke=TEAL)
    d.arrow(760, 150, 815, 140); d.arrow(760, 170, 815, 300)      # models -> Streamlit, API
    d.arrow(760, 280, 815, 180)                                   # predictions -> Streamlit only
    d.arrow(760, 400, 815, 190); d.arrow(760, 420, 815, 340)      # tables -> Streamlit, API
    d.arrow(940, 380, 940, 440)
    d.arrow(940, 260, 940, 200, dash=True)
    d.label(950, 232, "same scorer", size=11, color="#555", weight="400")
    return d.svg()


def protocol_diagram() -> str:
    d = Diagram(1100, 430)
    row = [["30 seeds", "42–71 (pre-registered)"], ["Stratified split", "60 / 20 / 20", "treatment × visit"],
           ["Encoder fit", "train rows only"], ["Tune + early stop", "on validation", "(grid per model)"],
           ["Score test once", "each model, each seed"], ["Qini per seed", "model and naive"]]
    x = 20
    for i, s in enumerate(row):
        d.box(x, 40, 160, 90, s, fill=LIGHT if i % 2 == 0 else "white")
        if i:
            d.arrow(x - 22, 85, x, 85)
        x += 182
    row2 = [["Paired ΔQini", "model − naive", "30 differences"], ["Nadeau–Bengio", "corrected t, 29 df", "variance × (1/30 + 1/3)"],
            ["Holm–Bonferroni", "across 5 uplift models", "per dataset/outcome"], ["Tier", "significant · marginal", "noise"]]
    x = 1100 - 20 - 4 * 160 - 3 * 50
    d.arrow(1000, 130, 1000, 175)
    xs = []
    for i, s in enumerate(row2):
        xx = 1100 - 20 - 160 - i * 210
        xs.append(xx)
        d.box(xx, 180, 160, 95, s, fill="white" if i % 2 else LIGHT, stroke=NAVY)
        if i:
            d.arrow(xx + 210, 227, xx + 160, 227)
    d.box(20, 320, 520, 90, ["Validation rows are reused for:", "budget choice and best-uplift-plan choice in the ₹ simulation",
                              "(test profit is reported at the validation-chosen budget)"], fill="#fff7e6", stroke="#c9a227")
    d.box(560, 320, 520, 90, ["Pre-registration", "hypotheses, seeds, test and α fixed before seeds 47–71 existed;",
                               "file sha256 logged; deviations note lists every later code change"], fill="#fff7e6",
          stroke="#c9a227")
    return d.svg()


def flow_diagram() -> str:
    d = Diagram(1100, 700)
    d.label(20, 28, "A. Offline pipeline (run once, about 3 h on the M4)")
    d.label(20, 368, "B. Online request flow (product UI)")
    d.band(10, 40, 1080, 300); d.band(10, 380, 1080, 310)
    stages = [["src.data", "download + verify"], ["src.eda", "balance, ATE"], ["src.split", "30 seeds"],
              ["src.cf_scaling", "Criteo forest size"], ["src.train", "tune on val, fit"], ["evaluate --score-val", "val scores"],
              ["src.evaluate", "test scores, Qini, t, Holm"], ["src.simulate", "₹ profit, crossover"],
              ["src.explain", "SHAP, segments"], ["api.calibration", "isotonic map"], ["src.report", "README §5"],
              ["pytest", "92 tests"]]
    for i, s in enumerate(stages):
        r, c = divmod(i, 6)
        x = 25 + c * 177
        y = 70 + r * 140
        d.box(x, y, 150, 80, s, fill="white")
        if c:
            d.arrow(x - 27, y + 40, x, y + 40)
    d.arrow(25 + 5 * 177 + 75, 150, 25 + 75, 210)
    flow = [["Upload CSV", "or demo customers"], ["Validate rows", "types, categories,", "ranges, duplicates"],
            ["30 S-learners", "+ 30 naive models", "mean, spread"], ["Isotonic map", "raw → calibrated"],
            ["Persona + reasons", "top 500 explained"], ["Columnar JSON", "≈ 5.9 MB at 50k rows"]]
    for i, s in enumerate(flow):
        x = 25 + i * 177
        d.box(x, 410, 150, 90, s, fill="#e8f1e9", stroke=TEAL)
        if i:
            d.arrow(x - 27, 455, x, 455)
    browser = [["Browser: lib/plan.ts", "rank by raw, sum calibrated", "100 budgets per slider move"],
               ["KPIs + profit curve", "model estimate", "best budget"], ["Measured card", "held-out profit at", "cost ÷ value"],
               ["Download", "e-mail list CSV"]]
    for i, s in enumerate(browser):
        x = 25 + i * 265
        d.box(x, 570, 235, 95, s, fill="white", stroke=TEAL)
        if i:
            d.arrow(x - 30, 617, x, 617)
    d.arrow(25 + 5 * 177 + 75, 500, 140, 570)
    d.label(700, 548, "row expand → POST /reasons", size=12, color="#555", weight="400")
    return d.svg()


# ---------------------------------------------------------------- forest plot of 30-seed ΔQini
def forest_plot() -> None:
    v = pd.read_csv(PROJ / "reports/tables/vs_naive_30seed.csv")
    v = v[(v.outcome == "visit") & (v.model != "random")]
    labels = {"tlearner": "T-learner", "slearner": "S-learner", "ct": "Class transf. (transformed outcome)",
              "ct_standard": "Class transf. (standard 50/50)", "cf": "Causal forest"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for ax, key, title in ((axes[0], "hillstrom_a", "Hillstrom A (Mens e-mail) / visit"),
                           (axes[1], "hillstrom_b", "Hillstrom B (Womens e-mail) / visit")):
        g = v[v.dataset == key].set_index("model").loc[list(labels)]
        y = range(len(g))[::-1]
        colors = [TEAL if t == "significant" else ("#c9a227" if t == "marginal" else "#8a9390") for t in g.tier]
        ax.hlines(list(y), g.ci95_low, g.ci95_high, color=colors, lw=2.2)
        ax.scatter(g.mean_diff, list(y), color=colors, s=46, zorder=3, edgecolor="white", linewidth=1.5)
        ax.axvline(0, color="black", lw=0.8)
        for yy, (_, r) in zip(y, g.iterrows()):
            ax.text(r.ci95_high + 0.002, yy, f"p Holm {r.p_holm:.3g}, wins {r.wins}/{r.n_seeds}", va="center", fontsize=8)
        ax.set_yticks(list(y), [labels[m] for m in g.index])
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("ΔQini vs naive (mean, 95% corrected CI)")
        ax.grid(axis="x", alpha=0.3)
        ax.set_xlim(min(-0.065, g.ci95_low.min() - 0.005), max(0.11, g.ci95_high.max() + 0.045))
    for t, c in (("significant (CI excludes 0 and Holm p < 0.05)", TEAL), ("marginal (CI excludes 0, not after Holm)", "#c9a227"),
                 ("noise (CI includes 0)", "#8a9390")):
        axes[1].plot([], [], "o-", color=c, label=t)
    fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=8.5, frameon=False)
    fig.suptitle("Pre-registered 30-seed test: every uplift model vs the naive model (Nadeau–Bengio CI, Holm over 5 models)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(A / "graph_forest_30seed.png", dpi=170)
    plt.close(fig)


def main() -> None:
    A.mkdir(exist_ok=True)
    forest_plot()
    svgs = {"fig_system.png": system_diagram(), "fig_protocol.png": protocol_diagram(), "fig_flow.png": flow_diagram()}
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=str(CHROME))
        pg = b.new_page(device_scale_factor=2)
        for name, svg in svgs.items():
            pg.set_content(f"<html><body style='margin:0'>{svg}</body></html>")
            pg.locator("svg").screenshot(path=str(A / name))
        for src, out, (w, h) in (("eda_hillstrom_b_3_ate_lift.html", "eda_ate.png", (1000, 520)),
                                 ("eda_hillstrom_b_4_smd.html", "eda_smd.png", (1000, 560)),
                                 ("eda_hillstrom_b_2_outcome_rates.html", "eda_rates.png", (1000, 520))):
            pg2 = b.new_page(viewport={"width": w, "height": h}, device_scale_factor=2)
            pg2.goto((PROJ / "reports/figures" / src).as_uri())
            pg2.wait_for_selector(".main-svg", timeout=30000)
            pg2.wait_for_timeout(800)
            pg2.screenshot(path=str(A / out))
            pg2.close()
        b.close()
    print(sorted(x.name for x in A.iterdir()))


if __name__ == "__main__":
    main()
