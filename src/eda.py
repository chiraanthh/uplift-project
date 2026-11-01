"""Phase 1: exploratory data analysis and randomisation check, per dataset.

Run:  python -m src.eda
Writes, for each dataset:
    reports/tables/<dataset>_ate.csv   raw ATE (treated mean - control mean) with 95% CI
    reports/tables/<dataset>_smd.csv   standardised mean difference per feature (randomisation check)
    reports/tables/<dataset>_overview.json   dtypes, missing values, duplicates, group sizes
    reports/figures/eda_<dataset>_*.html     8 interactive plotly charts

EDA is descriptive and runs on the full processed data, before any model sees
it. Nothing computed here feeds into training.
Charts are saved as HTML that loads plotly.js from a CDN (keeps each file ~10 KB
instead of ~4.5 MB). Viewing them needs an internet connection.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src import config
from src.data import load_dataset
from src.features import feature_columns
from src.utils import ensure_dirs, get_logger, write_json

ARM_NAMES = {1: "Treated", 0: "Control"}
ARM_COLORS = {"Treated": "#00798c", "Control": "#d1495b"}
SMD_THRESHOLD = 0.1
Z95 = 1.96   # 95% of a normal distribution lies within +-1.96 standard errors


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def overview(df: pd.DataFrame) -> dict:
    """Shape, dtypes, missing values per column, duplicate rows, and arm sizes."""
    return {
        "shape": list(df.shape),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_per_column": df.isna().sum().astype(int).to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "group_sizes": {ARM_NAMES[k]: int(v) for k, v in df["treatment"].value_counts().items()},
    }


def ate_table(df: pd.DataFrame, outcomes: list[str]) -> pd.DataFrame:
    """Raw average treatment effect per outcome with a normal-approximation 95% CI.

    ATE = mean(treated) - mean(control). Its standard error is
    sqrt(var_t / n_t + var_c / n_c). This is valid because treatment was randomised,
    and n is large enough for the normal approximation.
    """
    rows = []
    t = df["treatment"] == 1
    for y in outcomes:
        yt, yc = df.loc[t, y].astype(float), df.loc[~t, y].astype(float)
        ate = yt.mean() - yc.mean()
        se = np.sqrt(yt.var() / len(yt) + yc.var() / len(yc))   # .var() uses n-1 (sample variance)
        rows.append({"outcome": y, "treated_mean": yt.mean(), "control_mean": yc.mean(),
                     "ate": ate, "se": se, "ci95_low": ate - Z95 * se, "ci95_high": ate + Z95 * se,
                     "relative_lift_pct": 100 * ate / yc.mean() if yc.mean() else np.nan,
                     "n_treated": len(yt), "n_control": len(yc)})
    return pd.DataFrame(rows)


def smd_table(df: pd.DataFrame, key: str) -> pd.DataFrame:
    """Standardised mean difference (SMD) of every feature between the arms.

    SMD = (mean_t - mean_c) / sqrt((var_t + var_c) / 2). It's a unit-free size of the
    imbalance; |SMD| > 0.1 is the usual "worth a look" flag. In a properly randomised
    experiment, almost every feature should be well below 0.1.
    Categoricals are expanded to one 0/1 column per level first.
    """
    numeric, categorical = feature_columns(key)
    X = df[numeric].astype(float)
    if categorical:
        # get_dummies: one 0/1 column per category level (descriptive use only, no model).
        X = pd.concat([X, pd.get_dummies(df[categorical].astype(str), dtype=float)], axis=1)
    t = df["treatment"].to_numpy() == 1
    m1, m0 = X[t].mean(), X[~t].mean()
    v1, v0 = X[t].var(), X[~t].var()
    pooled = np.sqrt((v1 + v0) / 2).replace(0, np.nan)   # avoid divide-by-zero on constant columns
    out = pd.DataFrame({"feature": X.columns, "mean_treated": m1.values, "mean_control": m0.values,
                        "smd": ((m1 - m0) / pooled).values})
    out["abs_smd"] = out["smd"].abs()
    out["flag_gt_0.1"] = out["abs_smd"] > SMD_THRESHOLD
    return out.sort_values("abs_smd", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Charts (every chart has a title, axis labels and a legend)
# ---------------------------------------------------------------------------
def _arm(df: pd.DataFrame) -> pd.Series:
    return df["treatment"].map(ARM_NAMES)


def fig_group_sizes(df: pd.DataFrame, label: str) -> go.Figure:
    counts = _arm(df).value_counts().rename_axis("arm").reset_index(name="customers")
    fig = px.bar(counts, x="arm", y="customers", color="arm", color_discrete_map=ARM_COLORS,
                 text="customers", title=f"Group sizes: {label}")
    fig.update_layout(xaxis_title="Experiment arm", yaxis_title="Customers", legend_title="Arm")
    return fig


def fig_outcome_rates(ate: pd.DataFrame, label: str) -> go.Figure:
    """Mean outcome per arm with 95% CI error bars (one panel per outcome)."""
    fig = make_subplots(rows=1, cols=len(ate), subplot_titles=list(ate["outcome"]))
    for i, r in enumerate(ate.itertuples(), start=1):
        for arm, mean, n, col in (("Treated", r.treated_mean, r.n_treated, "Treated"),
                                  ("Control", r.control_mean, r.n_control, "Control")):
            # Per-arm SE: binomial for 0/1 outcomes; spend is shown without error bars.
            se = np.sqrt(mean * (1 - mean) / n) if 0 <= mean <= 1 and r.outcome != "spend" else 0
            fig.add_bar(x=[arm], y=[mean], name=arm, marker_color=ARM_COLORS[col],
                        error_y={"type": "data", "array": [Z95 * se]}, showlegend=(i == 1),
                        row=1, col=i)
        fig.update_xaxes(title_text="Arm", row=1, col=i)
        fig.update_yaxes(title_text="Mean outcome (rate or $)", row=1, col=i)
    fig.update_layout(title=f"Outcome per arm (95% CI): {label}", legend_title="Arm")
    return fig


def fig_ate(ate: pd.DataFrame, label: str) -> go.Figure:
    """Raw ATE per outcome with 95% CI, as relative lift so outcomes share an axis."""
    d = ate.assign(lift=100 * ate.ate / ate.control_mean,
                   err=100 * Z95 * ate.se / ate.control_mean)
    fig = px.bar(d, x="outcome", y="lift", error_y="err", color="outcome",
                 title=f"Raw treatment effect as % lift over control (95% CI): {label}")
    fig.update_layout(xaxis_title="Outcome", yaxis_title="Relative lift (%)", legend_title="Outcome")
    return fig


def fig_smd(smd: pd.DataFrame, label: str, top: int = 25) -> go.Figure:
    """'Love plot': |SMD| per feature with the 0.1 threshold line."""
    d = smd.head(top).iloc[::-1]   # largest at the top of a horizontal bar chart
    d = d.assign(status=np.where(d["flag_gt_0.1"], "> 0.1 (flag)", "<= 0.1 (balanced)"))
    fig = px.bar(d, x="abs_smd", y="feature", orientation="h", color="status",
                 color_discrete_map={"> 0.1 (flag)": "#d1495b", "<= 0.1 (balanced)": "#00798c"},
                 title=f"Randomisation check, |standardised mean difference|: {label}")
    fig.add_vline(x=SMD_THRESHOLD, line_dash="dash", annotation_text="0.1 threshold")
    fig.update_layout(xaxis_title="|SMD| (treated vs control)", yaxis_title="Feature",
                      legend_title="Balance", height=max(400, 22 * len(d)))
    return fig


def fig_feature_hist(df: pd.DataFrame, cols: list[str], label: str, bins: int = 40) -> go.Figure:
    """Normalised histograms per arm for a few numeric features.

    Histograms are computed with numpy and drawn as bars, so the HTML stores
    40 bar heights, not 1.4 million raw values.
    """
    fig = make_subplots(rows=1, cols=len(cols), subplot_titles=cols)
    for i, c in enumerate(cols, start=1):
        edges = np.histogram_bin_edges(df[c].astype(float), bins=bins)
        centers = (edges[:-1] + edges[1:]) / 2
        for code, arm in ARM_NAMES.items():
            h, _ = np.histogram(df.loc[df.treatment == code, c].astype(float), bins=edges, density=True)
            fig.add_bar(x=centers, y=h, name=arm, marker_color=ARM_COLORS[arm], opacity=0.6,
                        showlegend=(i == 1), row=1, col=i)
        fig.update_xaxes(title_text=c, row=1, col=i)
        fig.update_yaxes(title_text="Density", row=1, col=i)
    fig.update_layout(barmode="overlay", title=f"Feature distributions by arm: {label}", legend_title="Arm")
    return fig


def fig_rate_by_bin(df: pd.DataFrame, col: str, outcome: str, label: str, q: int = 10) -> go.Figure:
    """Outcome rate per arm across quantile bins of one feature: a first look at heterogeneity.

    Where the two lines are far apart, the treatment works better for that bin.
    """
    # qcut = equal-count bins; duplicates="drop" merges bins when many values are tied.
    bins = pd.qcut(df[col].astype(float), q=q, duplicates="drop")
    d = (df.assign(bin=bins.astype(str), arm=_arm(df), mid=bins.map(lambda b: b.mid).astype(float))
           .groupby(["mid", "bin", "arm"], observed=True)[outcome].mean().reset_index())
    fig = px.line(d, x="mid", y=outcome, color="arm", markers=True, color_discrete_map=ARM_COLORS,
                  hover_data=["bin"], title=f"{outcome} rate by {col} bin, per arm: {label}")
    fig.update_layout(xaxis_title=f"{col} (bin midpoint)", yaxis_title=f"{outcome} rate", legend_title="Arm")
    return fig


def fig_rate_by_category(df: pd.DataFrame, col: str, outcome: str, label: str) -> go.Figure:
    d = df.assign(arm=_arm(df)).groupby([col, "arm"], observed=True)[outcome].mean().reset_index()
    fig = px.bar(d, x=col, y=outcome, color="arm", barmode="group", color_discrete_map=ARM_COLORS,
                 title=f"{outcome} rate by {col}, per arm: {label}")
    fig.update_layout(xaxis_title=col, yaxis_title=f"{outcome} rate", legend_title="Arm")
    return fig


def fig_corr(df: pd.DataFrame, cols: list[str], label: str) -> go.Figure:
    corr = df[cols].astype(float).corr()
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                    title=f"Feature + outcome correlation (Pearson): {label}")
    fig.update_layout(xaxis_title="Column", yaxis_title="Column", coloraxis_colorbar_title="corr")
    return fig


def fig_spend_converters(df: pd.DataFrame, label: str) -> go.Figure:
    """Spend among buyers only (spend is 0 for everyone else)."""
    d = df[df["spend"] > 0].assign(arm=lambda x: _arm(x))
    fig = px.box(d, x="arm", y="spend", color="arm", color_discrete_map=ARM_COLORS, points="outliers",
                 title=f"Spend among converters, per arm: {label}")
    fig.update_layout(xaxis_title="Arm", yaxis_title="Spend ($)", legend_title="Arm")
    return fig


def fig_exposure(df: pd.DataFrame, label: str) -> go.Figure:
    """Criteo only: share of users actually exposed to an ad, and visit rate by exposure.

    Exposure is post-treatment (only treated users can be exposed), which is
    exactly why it must not be a model feature.
    """
    d = df.assign(arm=_arm(df), exposed=df["exposure"].map({1: "Exposed", 0: "Not exposed"}))
    g = d.groupby(["arm", "exposed"], observed=True).agg(users=("visit", "size"),
                                                         visit_rate=("visit", "mean")).reset_index()
    fig = px.bar(g, x="arm", y="visit_rate", color="exposed", barmode="group", text="users",
                 title=f"Visit rate by arm and ad exposure (bar label = users): {label}")
    fig.update_layout(xaxis_title="Arm", yaxis_title="Visit rate", legend_title="Exposure")
    return fig


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def build_figures(df: pd.DataFrame, key: str, ate: pd.DataFrame, smd: pd.DataFrame) -> dict[str, go.Figure]:
    """All charts for one dataset, keyed by a short name used in the filename."""
    label = config.DATASETS[key]["label"]
    figs = {
        "1_group_sizes": fig_group_sizes(df, label),
        "2_outcome_rates": fig_outcome_rates(ate, label),
        "3_ate_lift": fig_ate(ate, label),
        "4_smd": fig_smd(smd, label),
    }
    if config.DATASETS[key]["family"] == "hillstrom":
        figs["5_feature_hist"] = fig_feature_hist(df, ["history", "recency"], label)
        figs["6_visit_by_recency"] = fig_rate_by_bin(df, "recency", "visit", label)
        figs["7_visit_by_channel"] = fig_rate_by_category(df, "channel", "visit", label)
        figs["8_spend_converters"] = fig_spend_converters(df, label)
    else:
        figs["5_feature_hist"] = fig_feature_hist(df, ["f0", "f2", "f8", "f9"], label)
        figs["6_visit_by_f9"] = fig_rate_by_bin(df, "f9", "visit", label)
        figs["7_corr"] = fig_corr(df, config.CRITEO_FEATURES + ["visit", "conversion"], label)
        figs["8_exposure"] = fig_exposure(df, label)
    return figs


def run_eda(key: str, save: bool = True) -> dict:
    """Compute every EDA table and chart for one dataset; optionally save them to reports/."""
    df = load_dataset(key)
    outcomes = config.DATASETS[key]["outcomes"]
    info = overview(df)
    ate = ate_table(df, outcomes)
    smd = smd_table(df, key)
    figs = build_figures(df, key, ate, smd)
    if save:
        ensure_dirs()
        write_json(info, config.TABLES_DIR / f"{key}_overview.json")
        ate.to_csv(config.TABLES_DIR / f"{key}_ate.csv", index=False)
        smd.to_csv(config.TABLES_DIR / f"{key}_smd.csv", index=False)
        for name, fig in figs.items():
            fig.write_html(config.FIGURES_DIR / f"eda_{key}_{name}.html", include_plotlyjs="cdn")
    return {"df_head": df.head(), "overview": info, "ate": ate, "smd": smd, "figures": figs}


def main() -> None:
    logger = get_logger("eda")
    with pd.option_context("display.width", 200, "display.max_columns", 20,
                           "display.float_format", "{:.5f}".format):
        for key in config.DATASETS:
            res = run_eda(key)
            info = res["overview"]
            logger.info("===== %s =====", config.DATASETS[key]["label"])
            print(res["df_head"].to_string())
            logger.info("shape %s | missing %d | duplicates %d | groups %s", info["shape"],
                        sum(info["missing_per_column"].values()), info["duplicate_rows"], info["group_sizes"])
            print("\nRaw ATE (95% CI):\n" + res["ate"].to_string(index=False))
            print("\nRandomisation check, SMD (top 10 by |SMD|):\n"
                  + res["smd"].head(10).to_string(index=False))
            n_flag = int(res["smd"]["flag_gt_0.1"].sum())
            logger.info("%s: %d of %d features have |SMD| > %.1f%s", key, n_flag, len(res["smd"]),
                        SMD_THRESHOLD, " <- CHECK THESE" if n_flag else " (randomisation looks fine)")
            logger.info("Saved %d charts to %s\n", len(res["figures"]), config.FIGURES_DIR)


if __name__ == "__main__":
    main()
