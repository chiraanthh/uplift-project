"""Write files the web app is built and tested against.

    python -m api.export openapi  [web/openapi.json]          OpenAPI schema (no models needed)
    python -m api.export fixtures [web/tests/fixtures]        plan parity fixtures from api.planning

The fixtures pin web/lib/plan.ts to api/planning.py: vitest replays every input and compares every
output number (tolerance 1e-9). tests/test_api.py checks the saved fixtures still equal what
api.planning produces, so neither side can drift silently.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from src import config
from api.planning import compute_plan

WEB = config.ROOT / "web"


def toy_cases() -> list[dict]:
    """Inputs that hit the rounding, tie, sign, clamp and measured-interpolation edge cases. Model-free."""
    from api.engine import load_measured_table
    table = load_measured_table()
    rng = np.random.default_rng(7)
    cases = []

    def calib(raw):                               # any non-decreasing map will do for arithmetic parity
        return np.clip(np.asarray(raw) * 0.9 + 0.004, -0.01, None)

    def add(name, raw, budget, cost, value, cal=None):
        raw = np.asarray(raw, dtype=np.float64)
        cal = calib(raw) if cal is None else np.asarray(cal, dtype=np.float64)
        ids = [f"T{i:04d}" for i in range(len(raw))]
        cases.append({"name": name, "input": {
            "rows": [{"id": i, "uplift_raw": float(u), "uplift_calibrated": float(c)} for i, u, c in zip(ids, raw, cal)],
            "budget": budget, "cost_per_email_inr": cost, "value_per_visit_inr": value, "measured_table": table}})

    u50 = rng.normal(0.04, 0.03, 50)
    add("n50_half_rounding_pct1", u50, {"pct": 1}, 5.0, 548.235611164166)            # 0.5 -> 1 contact
    add("n50_half_rounding_pct3", u50, {"pct": 3}, 5.0, 548.235611164166)            # 1.5 -> 2
    u150 = rng.normal(0.04, 0.03, 150)
    add("n150_half_rounding_pct33", u150, {"pct": 33}, 12.5, 300.0)                  # 49.5 -> 50
    add("n150_fractional_pct", u150, {"pct": 12.5}, 3.0, 548.235611164166)
    tie = np.repeat([0.05, 0.02, -0.01, 0.05], 10)
    add("ties_in_raw_and_steps_in_calibrated", tie, {"pct": 25}, 5.0, 548.235611164166,
        cal=np.repeat([0.06, 0.011, 0.011, 0.06], 10))
    add("all_negative_uplift", -np.abs(rng.normal(0.01, 0.005, 30)), {"pct": 50}, 5.0, 548.0,
        cal=-np.abs(rng.normal(0.01, 0.005, 30)))
    add("single_customer", [0.03], {"pct": 1}, 5.0, 548.0)
    add("count_above_n", u50, {"count": 500}, 5.0, 548.0)
    add("count_mid_interpolated_measured", u150, {"count": 37}, 7.25, 410.5)          # cost*v0/value between grid points
    add("measured_at_grid_top", u150, {"pct": 60}, 50.0, 548.235611164166)            # exactly the last grid cost
    add("measured_out_of_range", u150, {"pct": 60}, 60.0, 548.235611164166)           # above the grid
    add("zero_cost_zero_value", u50, {"pct": 40}, 0.0, 0.0)                           # value 0: no measured block
    add("cost_26", rng.normal(0.042, 0.027, 400), {"pct": 30}, 26.0, 548.235611164166)
    add("random_2000_rows", rng.normal(0.042, 0.027, 2000), {"pct": 37}, 9.0, 548.235611164166)
    return cases


def sample_case() -> dict | None:
    """The first 200 /sample customers scored by the real ensemble (needs models)."""
    try:
        from api.engine import Engine, load_measured_table
        e = Engine()
    except RuntimeError:
        return None
    from api.validation import validate_records, TEMPLATE_COLUMNS
    valid = validate_records(e.sample_pool[:200], TEMPLATE_COLUMNS, e.spec).valid
    s = e.score(valid, reasons_top=0)
    return {"name": "sample_200_scored", "input": {
        "rows": [{"id": i, "uplift_raw": r, "uplift_calibrated": c}
                 for i, r, c in zip(s["ids"], s["uplift_raw"], s["uplift_calibrated"])],
        "budget": {"pct": 20}, "cost_per_email_inr": 5.0, "value_per_visit_inr": 548.235611164166,
        "measured_table": load_measured_table()}}


def expected(case: dict) -> dict:
    i = case["input"]
    return compute_plan([r["id"] for r in i["rows"]], [r["uplift_raw"] for r in i["rows"]],
                        [r["uplift_calibrated"] for r in i["rows"]], budget_pct=i["budget"].get("pct"),
                        budget_count=i["budget"].get("count"), cost=i["cost_per_email_inr"],
                        value=i["value_per_visit_inr"], measured_table=i.get("measured_table"))


def write_fixtures(out: Path) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    cases = toy_cases()
    s = sample_case()
    if s:
        cases.append(s)
    for c in cases:
        c["expected"] = expected(c)
    (out / "plan_cases.json").write_text(json.dumps({"generated_by": "python -m api.export fixtures",
                                                    "cases": cases}, indent=1))
    return [c["name"] for c in cases]


def write_openapi(path: Path) -> None:
    from api.main import app
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(app.openapi(), indent=2) + "\n")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "openapi":
        write_openapi(Path(sys.argv[2]) if len(sys.argv) > 2 else WEB / "openapi.json")
    elif what == "fixtures":
        print(write_fixtures(Path(sys.argv[2]) if len(sys.argv) > 2 else WEB / "tests" / "fixtures"))
    else:
        sys.exit(__doc__)
