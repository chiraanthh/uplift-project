"""Pydantic models for every request and response (they drive /docs and web/lib/api-types.ts)."""
from __future__ import annotations

from typing import Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

Scalar = Optional[Union[int, float, str]]


class Health(BaseModel):
    status: Literal["ok"]
    models_loaded: int
    dataset: str


class ErrorOut(BaseModel):
    detail: str


# ---------------------------------------------------------------- customers in
class CustomerIn(BaseModel):
    """One customer. Values are checked row by row (a bad row is reported, not fatal); extra keys are ignored."""
    model_config = ConfigDict(extra="allow", json_schema_extra={"example": {
        "id": "C00001", "recency": 3, "history": 250.0, "mens": 0, "womens": 1, "newbie": 0,
        "zip_code": "Urban", "channel": "Web"}})
    id: Scalar = Field(None, description="Your customer id (optional; row number if absent). Must be unique.")
    recency: Scalar = Field(None, description="Whole months since last purchase")
    history: Scalar = Field(None, description="Past-year spend in US$ (as in the training data)")
    mens: Scalar = Field(None, description="Bought men's items in the past year: 0 or 1")
    womens: Scalar = Field(None, description="Bought women's items in the past year: 0 or 1")
    newbie: Scalar = Field(None, description="New customer in the past year: 0 or 1")
    zip_code: Scalar = Field(None, description="Rural, Surburban (or Suburban) or Urban")
    channel: Scalar = Field(None, description="Multichannel, Phone or Web")


class SampleCustomer(BaseModel):
    id: str
    recency: int
    history: float
    mens: int
    womens: int
    newbie: int
    zip_code: str
    channel: str


class SampleOut(BaseModel):
    customers: list[SampleCustomer]
    source: str


# ---------------------------------------------------------------- scoring out
class Reason(BaseModel):
    feature: str
    value: Union[int, float, str]
    effect_pp: float = Field(description="SHAP value of the surrogate, percentage points of visit probability")
    text: str


class RowError(BaseModel):
    row: int
    id: str
    column: Optional[str]
    code: str
    value: str
    message: str


class BadRow(BaseModel):
    row: int
    id: str
    values: dict[str, str]
    errors: list[str]


class Warning_(BaseModel):
    code: str
    message: str
    column: Optional[str] = None
    count: int


class Validation(BaseModel):
    ok: bool = Field(description="True when at least one row was scored and no file-level problem exists")
    n_input: int
    n_scored: int
    n_invalid: int
    file_errors: list[str]
    missing_columns: list[str]
    extra_columns: list[str]
    errors: list[RowError] = Field(description="Row-level errors (first 1,000)")
    n_errors_total: int
    bad_rows: list[BadRow] = Field(description="Every rejected row with its original values (for download)")
    warnings: list[Warning_]
    pct_out_of_range: float = Field(description="% of scored rows with at least one out-of-range flag")


class Features(BaseModel):
    """Cleaned input values, one list per feature, aligned with `ids` ('Suburban' stored as 'Surburban')."""
    recency: list[int]
    history: list[float]
    mens: list[int]
    womens: list[int]
    newbie: list[int]
    zip_code: list[str]
    channel: list[str]


class ScoreOut(BaseModel):
    """Columnar (one list per field, aligned with `ids`) to keep 50,000-row responses small."""
    n_rows: int
    ids: list[str]
    features: Features
    uplift_raw: list[float] = Field(description="Mean S-learner uplift in P(visit) over the 30 seeds (ranking score)")
    uplift_calibrated: list[float] = Field(description="uplift_raw mapped to measured held-out uplift (used for KPIs)")
    uplift_std: list[float] = Field(description="Std of the raw uplift across the 30 seed models (ddof=1)")
    baseline: list[float] = Field(description="Mean P(visit | no e-mail)")
    naive_score: list[float] = Field(description="Mean naive P(visit) (ignores the e-mail)")
    persona: list[str] = Field(description="Label from calibrated uplift and baseline")
    out_of_range: dict[str, list[str]] = Field(description="id -> features outside the training range (only flagged ids)")
    reasons: dict[str, list[Reason]] = Field(description="id -> three reasons, for the best-ranked `reasons_limit` "
                                                         "customers only; POST /reasons for the rest")
    reasons_limit: int
    validation: Validation


class ReasonsOut(BaseModel):
    reasons: dict[str, list[Reason]]
    errors: list[RowError]


# ---------------------------------------------------------------- plan
class PlanRow(BaseModel):
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)
    id: str
    uplift_raw: float = Field(description="Ranking score")
    uplift_calibrated: float = Field(description="Value used for expected visits")


class Budget(BaseModel):
    pct: Optional[float] = Field(None, gt=0, le=100, description="% of customers to contact")
    count: Optional[int] = Field(None, ge=1, description="Number of customers to contact (capped at the total)")

    @model_validator(mode="after")
    def one_of(self):
        if (self.pct is None) == (self.count is None):
            raise ValueError("give exactly one of pct or count")
        return self


class PlanIn(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    rows: list[PlanRow] = Field(min_length=1)
    budget: Budget
    cost_per_email_inr: float = Field(ge=0)
    value_per_visit_inr: float = Field(ge=0)


class Option(BaseModel):
    contacts: int
    extra_visits: float
    profit_inr: float


class CurvePoint(BaseModel):
    budget_pct: int
    contacts: int
    extra_visits: float
    profit_inr: float


class Measured(BaseModel):
    """Held-out experiment results at the chosen cost and value (no model valuation)."""
    in_range: bool
    equivalent_cost_inr: Optional[float] = Field(description="Cost at the table's value per visit with the same "
                                                             "cost/value ratio")
    send_to_all_per_1000: Optional[float]
    naive_per_1000: Optional[float]
    uplift_per_1000: Optional[float]
    naive_budget_pct: Optional[float]
    uplift_budget_pct: Optional[float]
    uplift_ahead_splits: Optional[int]
    n_seeds: int
    best: Optional[Literal["send_to_all", "naive", "uplift"]]


class Best(BaseModel):
    budget_pct: int
    contacts: int
    extra_visits: float
    profit_inr: float
    profitable: bool


class PlanOut(BaseModel):
    n_customers: int
    contacts: int
    budget_pct_effective: float
    uplift: Option
    send_to_all: Option
    vs_send_to_all_inr: float
    curve: list[CurvePoint]
    best: Best
    targeted_ids: list[str]
    measured: Optional[Measured]


# ---------------------------------------------------------------- meta
class FeatureSpec(BaseModel):
    name: str
    type: Literal["integer", "number", "binary", "category"]
    label: str
    unit: Optional[str]
    description: str
    allowed: Optional[list[str]]
    allowed_labels: Optional[list[str]]
    train_min: Optional[float]
    train_max: Optional[float]
    example: Union[int, float, str]


class Defaults(BaseModel):
    value_per_visit_inr: float
    value_per_visit_source: str
    value_per_visit_usd: float
    fx_inr_per_usd: float
    cost_per_email_inr: float
    cost_min_inr: float
    cost_max_inr: float
    budget_pct: float


class PersonaDef(BaseModel):
    name: str
    action: Literal["target", "skip"]
    meaning: str
    rule: str


class Personas(BaseModel):
    thresholds: dict[str, float]
    definitions: list[PersonaDef]
    shares_reference: dict[str, float]
    shares_reference_note: str


class ModelInfo(BaseModel):
    uplift_model: str
    naive_model: str
    seeds: list[int]
    n_seeds: int
    reasons_model: str
    surrogate_r2_vs_seed42_model: float
    surrogate_r2_vs_30_model_mean: float
    surrogate_spearman_vs_30_model_mean: float
    uplift_std_pp_mean: float
    uplift_pp_percentiles: dict[str, float] = Field(description="Calibrated uplift percentiles (pp), reference rows")
    uplift_raw_pp_percentiles: dict[str, float]
    reasons_top: int
    reference_rows: int


class Calibration(BaseModel):
    slope: float
    intercept: float
    per_seed_slope_p10: float
    per_seed_slope_p90: float
    mean_predicted: float
    mean_measured: float
    top_decile_predicted: float
    top_decile_measured: float
    bottom_decile_predicted: float
    bottom_decile_measured: float
    verdict: str
    note: str
    n_seeds: int
    n_bins: int


class MeasuredTable(BaseModel):
    value_per_visit_inr: float
    n_rows: float
    n_seeds: int
    costs: list[float]
    send_to_all: list[float]
    naive: list[float]
    uplift: list[float]
    naive_budget_median: list[float]
    uplift_budget_median: list[float]
    uplift_ahead_splits: list[int]


class Verdict(BaseModel):
    outcome: str
    model: str
    model_label: str
    n_seeds: int
    wins: int
    mean_diff: float
    ci95_low: float
    ci95_high: float
    p_raw: float
    p_holm: Optional[float]
    tier: str
    verdict: str
    confirmatory: bool


class Crossover(BaseModel):
    cost_from_inr: float
    cost_to_inr: float
    ratio_from: float
    ratio_to: float
    value_per_visit_inr: float
    peak_advantage_inr: float
    peak_cost_inr: float
    splits_ahead_at_peak: int
    n_seeds: int
    meaning: str


class AtDefaultCost(BaseModel):
    cost_per_email_inr: float
    slearner_gain_vs_everyone_inr: float
    splits_better_than_everyone: int
    n_seeds: int
    chosen_budget_median_pct: float


class SegmentTest(BaseModel):
    variable: str
    p_holm: float
    differs: bool


class SegmentUplift(BaseModel):
    variable: str
    level: str
    uplift_pp: float
    ci95_low_pp: float
    ci95_high_pp: float
    n: int


class Evidence(BaseModel):
    crossover: Crossover
    at_default_cost: AtDefaultCost
    segments: list[SegmentTest]
    segment_uplift: list[SegmentUplift]


class Limits(BaseModel):
    max_rows: int
    max_csv_mb: float
    sample_max: int
    max_reasons: int


class DatasetInfo(BaseModel):
    key: str
    label: str
    outcome: str
    n_customers: int
    source: str


class Meta(BaseModel):
    dataset: DatasetInfo
    features: list[FeatureSpec]
    id_column: str
    template_columns: list[str]
    defaults: Defaults
    personas: Personas
    model: ModelInfo
    calibration: Calibration
    measured_table: MeasuredTable
    verdicts: list[Verdict]
    evidence: Evidence
    limits: Limits
    sample_label: str
    disclaimers: list[str]
    footer: str
    excluded: str
    links: dict[str, str]
