"""Small plotly charts for the examiner story: one chart per step, titled, labelled, with a legend."""
from __future__ import annotations

import plotly.graph_objects as go

from app.components.data import COLORS, LABEL, rgba

TREATED, CONTROL = "#6a4c93", "#8d8d8d"


def two_bars(names, values, lows, highs, colors, title, ytitle, legend_title, fmt="{:.1%}", height=360):
    """Bars with 95% CI whiskers; each bar is its own legend entry."""
    fig = go.Figure()
    for n, v, lo, hi, c in zip(names, values, lows, highs, colors):
        fig.add_bar(x=[n], y=[v], name=n, marker_color=c,
                    error_y={"type": "data", "symmetric": False, "array": [hi - v], "arrayminus": [v - lo]})
        # value label ABOVE the top of the error bar, so the whisker never crosses it
        fig.add_annotation(x=n, y=max(hi, v), text=f"<b>{fmt.format(v)}</b>", showarrow=False, yshift=14,
                           font={"size": 14, "color": "#262730"})
    top = max(max(highs), max(values))
    fig.update_layout(title=title, yaxis_title=ytitle, xaxis_title="", legend_title=legend_title, height=height,
                      bargap=0.45, margin={"t": 60}, yaxis={"range": [min(0, min(lows)) * 1.1, top * 1.25]})
    return fig


def experiment_chart(ate) -> go.Figure:
    t, c = ate.treated_mean, ate.control_mean
    # CI of each arm's rate (normal approximation from the counts in the ATE table)
    se_t = (t * (1 - t) / ate.n_treated) ** 0.5
    se_c = (c * (1 - c) / ate.n_control) ** 0.5
    return two_bars(["Got the e-mail (treated)", "No e-mail (control)"], [t, c],
                    [t - 1.96 * se_t, c - 1.96 * se_c], [t + 1.96 * se_t, c + 1.96 * se_c], [TREATED, CONTROL],
                    "Visit rate by group (Hillstrom B, all customers, 95% CI)", "Share who visited the website",
                    "Group")


def finding_chart(yes, no) -> go.Figure:
    return two_bars(["Bought womens items last year", "Did not"], [yes.uplift * 100, no.uplift * 100],
                    [yes.ci95_low * 100, no.ci95_low * 100], [yes.ci95_high * 100, no.ci95_high * 100],
                    [TREATED, CONTROL], "Extra visits caused by the Womens e-mail, by customer group (95% CI)",
                    "Extra visits (percentage points)", "Customer group", fmt="{:+.1f} pp")


def models_chart(m30, n_seeds: int) -> go.Figure:
    rows = [("naive", "Naive response (who will visit?)"), ("slearner", "S-learner (who visits because of it?)")]
    return two_bars([lab for _, lab in rows], [m30.loc[m, "qini_coef_mean"] for m, _ in rows],
                    [m30.loc[m, "qini_coef_mean"] - m30.loc[m, "qini_coef_std"] for m, _ in rows],
                    [m30.loc[m, "qini_coef_mean"] + m30.loc[m, "qini_coef_std"] for m, _ in rows],
                    [COLORS["naive"], COLORS["slearner"]],
                    f"How well each model finds persuadable customers (Qini, mean ± std over {n_seeds} splits)",
                    "Qini coefficient (0 = random, 1 = perfect)", "Model", fmt="{:.3f}")


def money_chart(curves, xo, cost: float) -> go.Figure:
    fig = go.Figure()
    for col, color, name in (("blanket", CONTROL, "E-mail everyone"),
                             ("naive_best", COLORS["naive"], "Naive model's best plan"),
                             ("uplift_best", COLORS["slearner"], "Uplift model's best plan")):
        x = curves.cost_per_contact_inr
        fig.add_scatter(x=x, y=curves[f"{col}_p90"], mode="lines", line={"width": 0}, showlegend=False,
                        hoverinfo="skip")
        fig.add_scatter(x=x, y=curves[f"{col}_p10"], mode="lines", line={"width": 0}, fill="tonexty",
                        fillcolor=rgba(color, 0.12), showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=x, y=curves[f"{col}_mean"], mode="lines", name=name, line={"color": color, "width": 3})
    fig.add_vrect(x0=xo.crossover_cost_mean_curve, x1=xo.ahead_window_end, fillcolor="#2a9d8f", opacity=0.10,
                  line_width=0, annotation_text=f"uplift wins: ₹{xo.crossover_cost_mean_curve:g}–₹{xo.ahead_window_end:g}",
                  annotation_position="top left")
    fig.add_vline(x=cost, line_dash="dot", line_color="black", annotation_text=f"your cost ₹{cost:g}")
    fig.add_hline(y=0, line_color="black", line_width=1)
    fig.update_layout(title="Profit per campaign (one test group of ~8.5K customers; band = 10th–90th percentile)",
                      xaxis_title="Cost of sending one e-mail (₹, assumption)", yaxis_title="Profit (₹)",
                      legend_title="Plan", height=420, margin={"t": 60})
    return fig


__all__ = ["experiment_chart", "finding_chart", "models_chart", "money_chart", "LABEL"]
