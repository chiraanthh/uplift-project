"""API tests: schema, parity with saved predictions, calibration, plan arithmetic, lazy reasons, errors, limits.

Skipped when the pipeline outputs (models, predictions) are absent, e.g. in a fresh clone.
"""
from __future__ import annotations

import io
import json

import numpy as np
import pandas as pd
import pytest

from src import config
from src.train import artifact_path

pytestmark = pytest.mark.skipif(
    not artifact_path(71, "hillstrom_b", "visit", "slearner").exists()
    or not (config.PREDICTIONS_DIR / "s71" / "hillstrom_b.parquet").exists(),
    reason="pipeline outputs missing (run README section 2)")

from fastapi.testclient import TestClient  # noqa: E402

from api import calibration as C, engine as E, planning  # noqa: E402
from api.export import WEB, expected, toy_cases  # noqa: E402
from api.main import app  # noqa: E402
from api.scoring import PERSONA_FEATURES, reason_text  # noqa: E402
from src.evaluate import predictions_path  # noqa: E402
from src.split import load_test_indices  # noqa: E402

GOOD = {"id": "A1", "recency": 3, "history": 250.0, "mens": 0, "womens": 1, "newbie": 0, "zip_code": "Urban",
        "channel": "Web"}
TOL = 10.0 ** -E.DECIMALS


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def eng(client):
    return client.app.state.engine


def _raw(eng, seed, n):
    """First n test rows of a seed's split as API rows, plus the saved predictions for them."""
    te = load_test_indices("hillstrom_b", seed)[:n]
    rows = [{"id": f"r{i}", **r} for i, r in zip(te, eng.df.iloc[te][PERSONA_FEATURES].to_dict("records"))]
    saved = pd.read_parquet(predictions_path(seed, "hillstrom_b")).set_index("row").loc[te]
    return rows, saved


def _plan(client, out, budget, cost, value):
    rows = [{"id": i, "uplift_raw": r, "uplift_calibrated": c}
            for i, r, c in zip(out["ids"], out["uplift_raw"], out["uplift_calibrated"])]
    r = client.post("/plan", json={"rows": rows, "budget": budget, "cost_per_email_inr": cost,
                                   "value_per_visit_inr": value})
    assert r.status_code == 200, r.text
    return r.json()


# ------------------------------------------------------------------ service + schema
def test_health_and_meta(client):
    assert client.get("/health").json() == {"status": "ok", "models_loaded": 60, "dataset": "hillstrom_b"}
    m = client.get("/meta").json()
    assert [f["name"] for f in m["features"]] == PERSONA_FEATURES
    assert m["model"]["n_seeds"] == 30 and m["model"]["seeds"] == list(range(42, 72))
    zip_spec = next(f for f in m["features"] if f["name"] == "zip_code")
    assert "Surburban" in zip_spec["allowed"] and "Suburban" in zip_spec["allowed_labels"]
    sim = json.loads((config.TABLES_DIR / "sim_assumptions.json").read_text())["values"]["hillstrom_b"]
    assert m["defaults"]["value_per_visit_inr"] == sim["inr"] and m["defaults"]["cost_per_email_inr"] == 5.0
    vs = pd.read_csv(config.TABLES_DIR / "vs_naive_30seed.csv").query("dataset == 'hillstrom_b'")
    assert len(m["verdicts"]) == len(vs)
    xo = pd.read_csv(config.TABLES_DIR / "cost_crossover.csv").query("dataset == 'hillstrom_b'").iloc[0]
    assert m["evidence"]["crossover"]["cost_from_inr"] == xo.crossover_cost_mean_curve
    assert m["personas"]["thresholds"]["baseline_median"] == json.loads(
        (config.TABLES_DIR / "persona_thresholds.json").read_text())["baseline_median"]
    assert abs(sum(m["personas"]["shares_reference"].values()) - 1) < 1e-9
    assert m["calibration"] == {k: v for k, v in json.loads(C.SUMMARY.read_text()).items() if k in m["calibration"]}
    mt = m["measured_table"]
    assert mt["n_seeds"] == 30 and len(mt["costs"]) == len(mt["send_to_all"]) == len(mt["uplift"])
    assert "Demo customers from the experiment" in m["sample_label"]


def test_openapi_lists_every_endpoint_and_matches_web_copy(client):
    spec = client.get("/openapi.json").json()
    for path in ("/health", "/meta", "/template.csv", "/sample", "/score", "/score/csv", "/reasons", "/plan"):
        assert path in spec["paths"], path
    for name in ("ScoreOut", "PlanIn", "PlanOut", "Meta", "CustomerIn", "Validation", "ReasonsOut", "Measured"):
        assert name in spec["components"]["schemas"], name
    saved = WEB / "openapi.json"
    if saved.exists():          # web/lib/api-types.ts is generated from this file: it must be current
        assert json.loads(saved.read_text()) == app.openapi(), "run: python -m api.export openapi"


def test_docs_served_from_local_assets(client):
    html = client.get("/docs").text
    assert "/static/swagger/swagger-ui-bundle.js" in html and "cdn.jsdelivr" not in html
    assert client.get("/static/swagger/swagger-ui-bundle.js").status_code == 200
    assert client.get("/static/swagger/swagger-ui.css").status_code == 200


def test_cors_only_localhost_3000(client):
    ok = client.options("/meta", headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "GET"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:3000"
    bad = client.get("/meta", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in bad.headers


def test_template_and_sample(client):
    t = pd.read_csv(io.StringIO(client.get("/template.csv").text))
    assert list(t.columns) == ["id"] + PERSONA_FEATURES and len(t) == 3
    body = client.get("/sample", params={"n": 200}).json()
    s = body["customers"]
    assert len(s) == 200 and len({c["id"] for c in s}) == 200
    assert body["source"].startswith("Demo customers from the experiment")
    assert not {"visit", "conversion", "spend", "treatment", "segment"} & set(s[0])
    assert s == client.get("/sample", params={"n": 200}).json()["customers"]          # fixed order
    assert client.get("/sample", params={"n": 0}).status_code == 422
    assert client.get("/sample", params={"n": 10**6}).status_code == 422


# ------------------------------------------------------------------ parity with saved predictions
@pytest.mark.parametrize("seed", [42, 57, 71])
def test_each_seed_member_matches_saved_predictions(eng, seed):
    """The ensemble's seed-s members reproduce the pipeline's saved scores on seed s's own test rows."""
    rows, saved = _raw(eng, seed, 400)
    U, _, N = eng.ens.per_seed(eng.ens.frame(rows))
    i = E.SEEDS.index(seed)
    np.testing.assert_allclose(U[i], saved["slearner__visit"].to_numpy(), atol=1e-6)
    np.testing.assert_allclose(N[i], saved["naive__visit"].to_numpy(), atol=1e-6)


def test_sample_scores_are_the_mean_of_the_seed_members_then_calibrated(client, eng):
    s = client.get("/sample", params={"n": 200}).json()["customers"]
    out = client.post("/score", json=s).json()
    assert out["validation"]["ok"] and out["n_rows"] == 200 and out["ids"] == [c["id"] for c in s]
    U, B, N = eng.ens.per_seed(eng.ens.frame(s))
    raw = U.mean(0)
    np.testing.assert_allclose(out["uplift_raw"], raw, atol=TOL)
    np.testing.assert_allclose(out["uplift_std"], U.std(0, ddof=1), atol=TOL)
    np.testing.assert_allclose(out["baseline"], B.mean(0), atol=TOL)
    np.testing.assert_allclose(out["naive_score"], N.mean(0), atol=TOL)
    knots_x, knots_y = C.load_map()
    cal = np.interp(raw, knots_x, knots_y)
    np.testing.assert_allclose(out["uplift_calibrated"], cal, atol=TOL)
    assert out["persona"] == [eng.ens.label(c, b) for c, b in zip(cal, B.mean(0))]
    # seed-42 member on these (seed-42 test) rows = the saved seed-42 predictions
    saved = pd.read_parquet(predictions_path(42, "hillstrom_b")).set_index("row").loc[[int(c["id"][1:]) for c in s]]
    np.testing.assert_allclose(U[0], saved["slearner__visit"].to_numpy(), atol=1e-6)


def test_reasons_are_the_surrogates_top_shap(client, eng):
    """Reasons = src.explain.reason_items on shap.TreeExplainer values of the existing surrogate."""
    import shap
    from src.explain import group_values, reason_items
    s = client.get("/sample", params={"n": 60}).json()["customers"]
    out = client.post("/score", json=s).json()
    assert set(out["reasons"]) == set(out["ids"])                                   # 60 < 500: all explained
    df = eng.ens.frame(s)
    X = eng.ens.sur_encoder.transform(df)
    g = group_values(np.asarray(shap.TreeExplainer(eng.ens.bundle["surrogate"]).shap_values(X)),
                     eng.ens.bundle["groups"])
    for i, cid in enumerate(out["ids"]):
        ref = reason_items(g.iloc[i], df.iloc[i])
        got = out["reasons"][cid]
        assert [r["feature"] for r in got] == [f for f, _, _ in ref]
        np.testing.assert_allclose([r["effect_pp"] for r in got], [v for _, _, v in ref], atol=1e-9)
        assert all(r["text"].endswith("e-mail effect") for r in got)


def test_reason_wording():
    assert reason_text("womens", 1, 1.2) == "Bought women's items in the past year: raises the e-mail effect"
    assert reason_text("recency", 1, -0.4) == "Last bought 1 month ago: lowers the e-mail effect"
    assert reason_text("zip_code", "Surburban", 0.3) == "Lives in a suburban area: raises the e-mail effect"
    assert reason_text("history_segment", "3) $200 - $350", 0.001).endswith("barely changes the e-mail effect")


# ------------------------------------------------------------------ calibration
def test_calibration_map_is_monotone_and_reproducible():
    t = pd.read_csv(C.TABLE)
    bins = t[t.kind == "bin"]
    assert len(bins) == 30 * C.N_BINS and bins.seed.nunique() == 30
    kx, ky = C.load_map()
    assert np.all(np.diff(kx) > 0) and np.all(np.diff(ky) >= -1e-15)             # non-decreasing map
    iso = C.fit_map(bins)
    probe = np.linspace(-0.05, 0.2, 501)
    np.testing.assert_allclose(C.apply_map(probe, kx, ky), iso.predict(probe), atol=1e-12)
    assert np.all(np.diff(C.apply_map(probe, kx, ky)) >= -1e-15)
    s = json.loads(C.SUMMARY.read_text())
    slope, intercept = C.weighted_line(bins.pred.to_numpy(), bins.measured.to_numpy(), bins.n.to_numpy(float))
    assert s["slope"] == pytest.approx(slope) and s["intercept"] == pytest.approx(intercept)
    assert ("understates" in s["verdict"]) == (s["mean_measured"] > s["mean_predicted"])


def test_calibration_bins_measure_treated_minus_control():
    p = pd.read_parquet(predictions_path(42, "hillstrom_b"), columns=["slearner__visit", "treatment", "visit"])
    b = C.decile_bins(p.slearner__visit.to_numpy(), p.visit.to_numpy(float), p.treatment.to_numpy())
    assert b.n.sum() == len(p) and len(b) == C.N_BINS and (b.pred.diff().dropna() >= 0).all()
    top = p.iloc[np.argsort(p.slearner__visit.to_numpy(), kind="stable")[-b.n.iloc[-1]:]]
    want = top[top.treatment == 1].visit.mean() - top[top.treatment == 0].visit.mean()
    assert b.measured.iloc[-1] == pytest.approx(want)


def test_plan_kpis_use_calibrated_uplift(client):
    s = client.get("/sample", params={"n": 200}).json()["customers"]
    out = client.post("/score", json=s).json()
    p = _plan(client, out, {"pct": 30}, 5.0, 548.0)
    cal = dict(zip(out["ids"], out["uplift_calibrated"]))
    assert p["uplift"]["extra_visits"] == pytest.approx(sum(cal[i] for i in p["targeted_ids"]), abs=1e-9)
    assert p["send_to_all"]["extra_visits"] == pytest.approx(sum(out["uplift_calibrated"]), abs=1e-9)
    raw = dict(zip(out["ids"], out["uplift_raw"]))
    assert [raw[i] for i in p["targeted_ids"]] == sorted((raw[i] for i in p["targeted_ids"]), reverse=True)
    assert "naive" not in p and "vs_naive_inr" not in p and p["measured"]["in_range"]


def test_acceptance_recommendations_at_5_and_26(client):
    """Sample data: at ₹5 the best budget is within 10 points of send-to-all; at ₹26 the plan targets."""
    s = client.get("/sample", params={"n": 200}).json()["customers"]
    out = client.post("/score", json=s).json()
    value = client.get("/meta").json()["defaults"]["value_per_visit_inr"]
    p5 = _plan(client, out, {"pct": 20}, 5.0, value)
    assert p5["best"]["budget_pct"] >= 90 and p5["measured"]["best"] == "send_to_all"
    p26 = _plan(client, out, {"pct": 20}, 26.0, value)
    assert p26["best"]["profitable"] and p26["best"]["budget_pct"] < 90
    assert p26["measured"]["best"] == "uplift"


# ------------------------------------------------------------------ lazy reasons
def test_score_returns_reasons_for_the_top_500_only_and_reasons_endpoint_fills_the_rest(client, eng):
    s = client.get("/sample", params={"n": 700}).json()["customers"]
    out = client.post("/score", json=s).json()
    assert out["reasons_limit"] == E.REASONS_TOP == 500 and len(out["reasons"]) == 500
    top = {out["ids"][i] for i in np.argsort(-np.asarray(out["uplift_raw"]), kind="stable")[:500]}
    assert set(out["reasons"]) == top
    rest = [c for c in s if c["id"] not in out["reasons"]][:3]
    r = client.post("/reasons", json=rest).json()
    assert set(r["reasons"]) == {c["id"] for c in rest} and r["errors"] == []
    ref = eng.ens.reasons(eng.ens.frame(rest))
    for c, want in zip(rest, ref):
        assert r["reasons"][c["id"]] == json.loads(json.dumps(want))
    assert client.post("/reasons", json=[GOOD] * (E.MAX_REASONS + 1)).status_code == 413
    bad = client.post("/reasons", json=[{**GOOD, "zip_code": "Metro"}]).json()
    assert bad["reasons"] == {} and bad["errors"][0]["code"] == "unseen_category"


# ------------------------------------------------------------------ validation + errors
def test_row_level_errors_do_not_block_good_rows(client):
    bad = [GOOD,
           {**GOOD, "id": "B1", "recency": "2.5", "mens": "yes", "zip_code": "Metro"},
           {**GOOD, "id": "B2", "history": "-1"},
           {**GOOD, "id": "B3", "channel": None},
           {**GOOD, "id": "A1"},                                         # duplicate id
           {**GOOD, "id": "W1", "zip_code": "Suburban", "recency": 15, "mens": 0, "womens": 0}]
    v = client.post("/score", json=bad).json()
    val = v["validation"]
    assert val["n_input"] == 6 and val["n_scored"] == 2 and val["n_invalid"] == 4
    codes = {(e["id"], e["column"], e["code"]) for e in val["errors"]}
    assert {("B1", "recency", "wrong_type"), ("B1", "mens", "wrong_type"), ("B1", "zip_code", "unseen_category"),
            ("B2", "history", "out_of_bounds"), ("B3", "channel", "missing_value"),
            ("A1", "id", "duplicate_id")} <= codes
    assert [b["id"] for b in val["bad_rows"]] == ["B1", "B2", "B3", "A1"]
    w = v["ids"].index("W1")
    assert v["features"]["zip_code"][w] == "Surburban" and set(v["out_of_range"]["W1"]) == {"recency", "mens+womens"}
    assert {x["code"] for x in val["warnings"]} == {"alias", "out_of_range"}
    assert val["pct_out_of_range"] == 50.0


def test_csv_missing_extra_columns_and_ragged_rows(client):
    def up(text, name="c.csv"):
        return client.post("/score/csv", files={"file": (name, text.encode(), "text/csv")})
    head = "id,recency,history,mens,womens,newbie,zip_code,channel"
    r = up(f"{head},visit,history_segment\nA,3,250,0,1,0,Urban,Web,1,x\nB,3,250,0,1,0,Urban,Web\n").json()["validation"]
    assert r["n_scored"] == 1 and r["extra_columns"] == ["visit", "history_segment"]
    assert r["errors"][0]["code"] == "wrong_field_count" and r["bad_rows"][0]["id"] == "B"
    r = up("id,recency,history\nA,3,250\n").json()["validation"]
    assert not r["ok"] and r["n_scored"] == 0 and set(r["missing_columns"]) == {"mens", "womens", "newbie",
                                                                                "zip_code", "channel"}
    assert "Missing required columns" in r["file_errors"][0]
    r = up("﻿" + head + "\n\nA,3,250,0,1,0,Urban,Web\n\n").json()["validation"]   # BOM + blank lines
    assert r["ok"] and r["n_scored"] == 1
    assert up("").status_code == 400
    assert up(head.replace("mens", "womens", 1) + "\n").status_code == 400            # duplicate column names
    bad_bytes = client.post("/score/csv", files={"file": ("x.csv", b"\xff\xfe\x00bad", "text/csv")})
    assert bad_bytes.status_code == 400 and "UTF-8" in bad_bytes.json()["detail"]


def test_json_schema_errors_are_422(client):
    assert client.post("/score", json={"not": "a list"}).status_code == 422
    assert client.post("/score", json=[{**GOOD, "recency": [1, 2]}]).status_code == 422
    assert client.post("/plan", json={"rows": [], "budget": {"pct": 10}, "cost_per_email_inr": 5,
                                      "value_per_visit_inr": 1}).status_code == 422
    one = [{"id": "a", "uplift_raw": 0.1, "uplift_calibrated": 0.1}]
    for budget in ({"pct": 0}, {"pct": 101}, {"count": 0}, {}, {"pct": 5, "count": 3}):
        assert client.post("/plan", json={"rows": one, "budget": budget, "cost_per_email_inr": 5,
                                          "value_per_visit_inr": 1}).status_code == 422, budget
    assert client.post("/plan", json={"rows": one, "budget": {"pct": 5}, "cost_per_email_inr": -1,
                                      "value_per_visit_inr": 1}).status_code == 422
    assert client.post("/plan", json={"rows": one * 2, "budget": {"pct": 5}, "cost_per_email_inr": 1,
                                      "value_per_visit_inr": 1}).status_code == 422          # duplicate ids


# ------------------------------------------------------------------ size limits (nothing big is scored)
def test_row_limit(client):
    r = client.post("/score", json=[{"id": str(i)} for i in range(E.MAX_ROWS + 1)])
    assert r.status_code == 413 and "50,000" in r.json()["detail"]
    plan_rows = [{"id": str(i), "uplift_raw": 0.0, "uplift_calibrated": 0.0} for i in range(E.MAX_ROWS + 1)]
    assert client.post("/plan", json={"rows": plan_rows, "budget": {"pct": 1}, "cost_per_email_inr": 1,
                                      "value_per_visit_inr": 1}).status_code == 413
    csv_rows = "id,recency\n" + "x,1\n" * (E.MAX_ROWS + 1)
    assert client.post("/score/csv", files={"file": ("c.csv", csv_rows.encode(), "text/csv")}).status_code == 413


def test_csv_size_limit(client):
    big = b"id,recency\n" + b"x" * (E.MAX_CSV_BYTES + 10)
    r = client.post("/score/csv", files={"file": ("big.csv", big, "text/csv")})
    assert r.status_code == 413 and "MB" in r.json()["detail"]


# ------------------------------------------------------------------ plan arithmetic
def test_plan_arithmetic_on_toy_data(client):
    # ranked by raw (a, c, d, b); valued by calibrated
    rows = [{"id": "a", "uplift_raw": 0.10, "uplift_calibrated": 0.09},
            {"id": "b", "uplift_raw": -0.02, "uplift_calibrated": 0.01},
            {"id": "c", "uplift_raw": 0.04, "uplift_calibrated": 0.05},
            {"id": "d", "uplift_raw": 0.01, "uplift_calibrated": 0.02}]
    p = client.post("/plan", json={"rows": rows, "budget": {"pct": 50}, "cost_per_email_inr": 5,
                                   "value_per_visit_inr": 100}).json()
    assert p["contacts"] == 2 and p["targeted_ids"] == ["a", "c"]
    assert p["uplift"] == {"contacts": 2, "extra_visits": pytest.approx(0.14), "profit_inr": pytest.approx(4.0)}
    assert p["send_to_all"]["extra_visits"] == pytest.approx(0.17)
    assert p["send_to_all"]["profit_inr"] == pytest.approx(-3.0)
    assert p["vs_send_to_all_inr"] == pytest.approx(7.0)
    assert len(p["curve"]) == 100 and p["curve"][0]["contacts"] == 1 and p["curve"][-1]["contacts"] == 4
    # 1 contact: 9 - 5 = 4; 2 contacts: 14 - 10 = 4 (float ties possible) -> best is 1 or 2 contacts at ₹4
    assert p["best"]["contacts"] in (1, 2) and p["best"]["profit_inr"] == pytest.approx(4.0)
    q = client.post("/plan", json={"rows": rows, "budget": {"count": 3}, "cost_per_email_inr": 50,
                                   "value_per_visit_inr": 100}).json()
    assert q["contacts"] == 3 and not q["best"]["profitable"]


def test_measured_interpolation():
    t = {"value_per_visit_inr": 500.0, "n_rows": 1000.0, "n_seeds": 3, "costs": [1.0, 2.0, 3.0],
         "send_to_all": [100.0, 50.0, 0.0], "naive": [90.0, 60.0, 30.0], "uplift": [80.0, 55.0, 40.0],
         "naive_budget_median": [100.0, 80.0, 50.0], "uplift_budget_median": [90.0, 70.0, 40.0],
         "uplift_ahead_splits": [0, 1, 3]}
    m = planning.measured_at(t, 1.5, 500.0)                                          # halfway between 1 and 2
    assert m["in_range"] and m["send_to_all_per_1000"] == pytest.approx(75.0) and m["best"] == "send_to_all"
    m = planning.measured_at(t, 5.0, 1000.0)                                          # same ratio as 2.5 at 500
    assert m["equivalent_cost_inr"] == pytest.approx(2.5)
    assert m["uplift_per_1000"] == pytest.approx(1000 / 500 * 47.5) and m["best"] == "uplift"
    assert m["uplift_budget_pct"] == 40.0                                             # nearest grid point (t = .5)
    assert not planning.measured_at(t, 0.5, 500.0)["in_range"]
    assert not planning.measured_at(t, 1.0, 0.0)["in_range"]
    assert planning.measured_at(None, 1.0, 1.0) is None


def test_contacts_rounding_is_half_up():
    assert planning.contacts_for_pct(1, 50) == 1
    assert planning.contacts_for_pct(3, 50) == 2
    assert planning.contacts_for_pct(5, 50) == 3           # 2.5 -> 3 (np.round would give 2)
    assert planning.contacts_for_pct(33, 150) == 50        # 49.5 -> 50
    assert planning.contacts_for_pct(100, 7) == 7 and planning.contacts_for_pct(0.1, 7) == 1


def test_plan_ties_keep_input_order():
    p = planning.compute_plan(["x", "y", "z"], [0.1, 0.1, 0.1], [0.1, 0.1, 0.1], budget_count=2, cost=0, value=1)
    assert p["targeted_ids"] == ["x", "y"]


def test_saved_parity_fixtures_are_current():
    """web/tests/fixtures/plan_cases.json (read by vitest) must equal what api.planning produces now."""
    path = WEB / "tests" / "fixtures" / "plan_cases.json"
    if not path.exists():
        pytest.skip("fixtures not generated yet: python -m api.export fixtures")
    saved = json.loads(path.read_text())["cases"]
    toys = {c["name"]: c for c in toy_cases()}
    for case in saved:
        if case["name"] in toys:
            assert case["input"] == json.loads(json.dumps(toys[case["name"]]["input"])), case["name"]
        assert json.loads(json.dumps(expected(case))) == case["expected"], case["name"]
    assert {c["name"] for c in saved} >= set(toys) | {"sample_200_scored"}


def test_plan_endpoint_matches_parity_fixtures(client):
    """The same fixtures vitest replays through lib/plan.ts, sent through POST /plan (Pydantic in and out)."""
    path = WEB / "tests" / "fixtures" / "plan_cases.json"
    if not path.exists():
        pytest.skip("fixtures not generated yet: python -m api.export fixtures")
    for case in json.loads(path.read_text())["cases"]:
        got = client.post("/plan", json=case["input"])
        assert got.status_code == 200, case["name"]
        assert got.json() == case["expected"], case["name"]
