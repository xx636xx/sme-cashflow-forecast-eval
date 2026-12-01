"""Pydantic v2 data contracts for SME cashflow backtesting and runway alerts."""

from __future__ import annotations

from pydantic import BaseModel, Field


class WeeklyCashflowRow(BaseModel):
    week_idx: int = Field(ge=0)
    iso_week: str
    year: int
    week_of_year: int = Field(ge=1, le=52)
    is_month_end_payroll: bool
    is_extra_pay_week: bool
    is_quarterly_tax_week: bool
    inflows_eur: float
    outflows_eur: float
    net_cashflow_eur: float
    ending_cash_eur: float


class ForecastPoint(BaseModel):
    model_name: str
    origin_week_idx: int
    target_week_idx: int
    horizon_weeks: int = Field(ge=1)
    iso_week: str
    actual_net_eur: float
    pred_p50_eur: float
    pred_p10_eur: float
    pred_p90_eur: float
    actual_ending_cash_eur: float
    pred_ending_cash_p50_eur: float
    pred_ending_cash_p10_eur: float


class ModelMetrics(BaseModel):
    model_name: str
    display_name: str
    horizon_1w_wape_pct: float
    horizon_1w_mae_eur: float
    horizon_1w_rmse_eur: float
    horizon_4w_cash_mae_eur: float
    pinball_loss_p10_eur: float
    p10_empirical_coverage_pct: float
    crunch_alert_recall_pct: float
    crunch_alert_precision_pct: float
    crunch_false_alarm_rate_pct: float
    detected_crunch_weeks: int
    total_actual_crunch_weeks: int


class RunwayAlert(BaseModel):
    iso_week: str
    target_week_idx: int
    origin_week_idx: int
    model_name: str
    predicted_p10_cash_eur: float
    actual_ending_cash_eur: float
    safety_floor_eur: float
    is_true_crunch: bool
    alert_status: str


class BacktestReport(BaseModel):
    dataset_weeks: int
    train_burn_in_weeks: int
    test_weeks: int
    safety_floor_eur: float
    initial_cash_eur: float
    models: list[ModelMetrics]
    alerts_summary: dict[str, int]
