"""Page 2: model comparison (Qini with bands, 5-seed tables, Holm-corrected verdict badges, rank overlap)."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.views.common import COLORS, LABEL, TABLE_LABEL, badge, ds_label, load_predictions, load_table, rgba
from src import config


def _tables(key: str, outcome: str, master_file: str, vs_file: str, n_seeds: int) -> None:
    """Mean ± std table and the vs-naive table (with Holm badges) for one set of seeds."""
    st.markdown(f"**Mean ± std over {n_seeds} seeds (each seed = new split, models retrained)**")
    master = load_table(master_file)
    mt = master[(master.dataset == key) & (master.outcome == outcome)]
    st.dataframe(mt[["model", "qini_coef", "auuc", "uplift@10%", "uplift@20%", "uplift@30%", "n_seeds"]]
                 .assign(model=lambda d: d.model.map(TABLE_LABEL)), hide_index=True)
    st.markdown(f"**Each model vs the naive response model ({n_seeds} seeds, Holm-corrected)**")
    vs = load_table(vs_file)
    vt = vs[(vs.dataset == key) & (vs.outcome == outcome)].copy()
    vt["badge"] = [badge(t, d) for t, d in zip(vt.tier, vt.mean_diff)]
    # Pre-format numbers as text: no "None" for random's p Holm, and no clipped verdict sentence (the badge says it).
    show = pd.DataFrame({"model": vt.model.map(TABLE_LABEL), "badge": vt.badge, "wins": vt.wins, "n_seeds": vt.n_seeds,
                         "mean_diff": vt.mean_diff.map("{:+.4f}".format),
                         "95% CI": [f"[{a:+.4f}, {b:+.4f}]" for a, b in zip(vt.ci95_low, vt.ci95_high)],
                         "p_raw": vt.p_raw.map("{:.3f}".format),
                         "p_holm": vt.p_holm.map(lambda x: "n/a (baseline)" if pd.isna(x) else f"{x:.3f}")})
    st.dataframe(show, hide_index=True)                   # automatic widths fit every column now
    st.caption("CT = class transformation.")


def _calibration() -> None:
    """Read-only: predicted vs measured uplift on held-out rows (api.calibration), as used by the product planner."""
    import json
    st.subheader("Calibration: is the S-learner's predicted uplift what was measured? (Hillstrom B, visit)")
    t = load_table("uplift_calibration.csv")
    s = json.loads((config.TABLES_DIR / "uplift_calibration_summary.json").read_text())
    bins, pooled, curve = t[t.kind == "bin"], t[t.kind == "pooled"], t[t.kind == "curve"]
    fig = go.Figure()
    fig.add_scatter(x=bins.pred * 100, y=bins.measured * 100, mode="markers", name="one decile of one split",
                    marker={"size": 5, "color": COLORS["random"], "opacity": 0.45})
    fig.add_scatter(x=pooled.pred * 100, y=pooled.measured * 100, mode="markers", name="decile mean over splits",
                    marker={"size": 10, "color": COLORS["naive"]})
    fig.add_scatter(x=curve.pred * 100, y=curve.measured * 100, mode="lines", name="isotonic map (product planner)",
                    line={"color": COLORS["slearner"], "width": 2})
    lo, hi = float(min(bins.pred.min(), bins.measured.min()) * 100), float(max(bins.pred.max(), bins.measured.max()) * 100)
    fig.add_scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="perfect calibration", line={"color": "black", "width": 1})
    fig.update_layout(title=f"Predicted vs measured uplift, {s['n_seeds']} splits × {s['n_bins']} deciles (test rows)",
                      xaxis_title="Predicted uplift (pp, decile mean)", yaxis_title="Measured uplift: treated − control (pp)",
                      legend_title="Points", height=480)
    st.plotly_chart(fig)
    st.caption(f"Weighted fit: measured = {s['slope']:.2f} × predicted {s['intercept'] * 100:+.2f} pp (per-split slopes "
               f"p10–p90 {s['per_seed_slope_p10']:.2f}–{s['per_seed_slope_p90']:.2f}). Mean predicted "
               f"{s['mean_predicted'] * 100:.2f} pp vs measured {s['mean_measured'] * 100:.2f} pp: the model "
               f"{s['verdict']}. {s['note']}")


def render(key: str) -> None:
    spec = config.DATASETS[key]
    st.header(f"Model comparison: {ds_label(key)}")
    outcome = st.selectbox("Outcome", spec["outcomes"], index=spec["outcomes"].index(spec["primary"]), key="cmp_out")
    available = config.models_for(key, outcome)
    chosen = st.multiselect("Models on the chart", available, default=available, format_func=lambda m: LABEL[m],
                            key="cmp_models")

    bands = load_table(f"qini_bands_{key}_{outcome}.csv")
    fig = go.Figure()
    for m in chosen:
        b = bands[bands.model == m]
        # Band: upper edge, then lower edge filled up to it ("tonexty").
        fig.add_scatter(x=b.pct, y=b.band_high, mode="lines", line={"width": 0}, showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=b.pct, y=b.band_low, mode="lines", line={"width": 0}, fill="tonexty",
                        fillcolor=rgba(COLORS[m], 0.15), showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=b.pct, y=b.qini, mode="lines", name=LABEL[m], line={"color": COLORS[m], "width": 2})
    end = bands[bands.model == available[0]].qini.iloc[-1]
    fig.add_scatter(x=[0, 100], y=[0, end], mode="lines", name="Random (expected)",
                    line={"color": COLORS["random"], "dash": "dash"})
    fig.update_layout(title=f"Qini curves with bootstrap 95% bands (seed-42 test set): {spec['label']}, {outcome}",
                      xaxis_title="Customers targeted (% of test set, best-scored first)",
                      yaxis_title=f"Incremental {outcome}" + (" ($)" if outcome == "spend" else "s"),
                      legend_title="Model (shaded = 95% band)", height=500)
    st.plotly_chart(fig)

    ext = key in config.EXTENDED_DATASETS and (config.TABLES_DIR / "vs_naive_30seed.csv").exists()
    if ext:
        st.success(f"**Pre-registered {len(config.EXTENDED_SEEDS)}-seed verdicts** (Hillstrom; see "
                   "reports/preregistration.md). Visit is confirmatory; conversion and spend are exploratory.")
        _tables(key, outcome, "master_results_30seed.csv", "vs_naive_30seed.csv", len(config.EXTENDED_SEEDS))
        with st.expander(f"History: the original {len(config.EVAL_SEEDS)}-seed verdicts"):
            _tables(key, outcome, "master_results.csv", "vs_naive.csv", len(config.EVAL_SEEDS))
    else:
        st.info(f"**{len(config.EVAL_SEEDS)}-seed verdicts** (Criteo was not extended: training one Criteo seed takes "
                "~25 min).")
        _tables(key, outcome, "master_results.csv", "vs_naive.csv", len(config.EVAL_SEEDS))
    st.caption("🟢/🔴 significant better/worse = 95% CI excludes 0 **and** Holm-adjusted p < 0.05 (across the uplift "
               "models of this dataset/outcome). 🟡/🟠 marginal better/worse = CI excludes 0 but not after Holm: "
               "consistent direction, not proven. ⚪ noise = CI includes 0. CI = Nadeau–Bengio corrected resampled "
               "t-interval over overlapping splits. Random is a baseline outside the Holm family. Bands above = "
               "seed-42 test noise only.")

    if key == "hillstrom_b" and (config.TABLES_DIR / "uplift_calibration.csv").exists():
        _calibration()

    st.subheader("Rank overlap: does the uplift model pick different customers than naive?")
    ov = load_table("overlap.csv")
    ot = ov[(ov.dataset == key) & (ov.outcome == outcome)]
    best_m = ot[ot.is_best_uplift_model].model.iloc[0]
    models_o = list(ot.model)
    m_sel = st.selectbox("Uplift model", models_o, index=models_o.index(best_m), key="ovl_model",
                         format_func=lambda m: LABEL[m] + (" (best mean Qini)" if m == best_m else ""))
    row = ot.set_index("model").loc[m_sel]
    c = st.columns(3)
    c[0].metric("Spearman ρ (naive vs uplift score)", f"{row.spearman_vs_naive:.2f}")
    c[1].metric("Top-10% overlap", f"{row.top10_overlap:.0%}")
    c[2].metric("Mean ΔQini vs naive (5 seeds)", f"{row.mean_diff_vs_naive:+.4f}")
    cols = ("treatment", f"naive__{outcome}", f"{m_sel}__{outcome}")
    preds = load_predictions(key, cols)
    sample = preds.sample(n=min(5000, len(preds)), random_state=config.SEED)    # 5K points keep the chart fast
    fig = go.Figure()
    for arm, color in ((1, COLORS["tlearner"]), (0, COLORS["naive"])):
        d = sample[sample.treatment == arm]
        fig.add_scattergl(x=d[cols[1]], y=d[cols[2]], mode="markers", name="treated" if arm else "control",
                          marker={"size": 4, "opacity": 0.45, "color": color})
    fig.update_layout(title=f"Naive score vs {LABEL[m_sel]} uplift score (5,000 seed-42 test customers), "
                            f"Spearman ρ = {row.spearman_vs_naive:.2f}",
                      xaxis_title=f"Naive model: predicted {outcome}", yaxis_title=f"{LABEL[m_sel]}: predicted uplift",
                      legend_title="Arm", height=500)
    st.plotly_chart(fig)
    st.caption(f"Verdict vs naive: **{badge(row.tier, row.mean_diff_vs_naive)}** ({row.verdict}). High ρ: both models "
               "put the same customers first, so naive gets most of the uplift 'for free'. Low ρ: the uplift model "
               "targets different people; that only pays off if those people really are more persuadable.")
