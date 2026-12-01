"""Strict rolling-origin expanding-window backtest & liquidity runway evaluation."""

from __future__ import annotations

import math
import numpy as np

from cashflow_eval.models import BaseForecaster, get_all_forecasters
from cashflow_eval.schemas import (
    BacktestReport,
    ForecastPoint,
    ModelMetrics,
    RunwayAlert,
    WeeklyCashflowRow,
)


def pinball_loss(actual: np.ndarray, pred_q: np.ndarray, q: float = 0.10) -> float:
    """Compute mean quantile (pinball) loss at quantile q."""
    diff = actual - pred_q
    return float(np.mean(np.maximum(q * diff, (q - 1.0) * diff)))


def run_rolling_backtest(
    ledger: list[WeeklyCashflowRow],
    forecasters: list[BaseForecaster] | None = None,
    train_burn_in: int = 104,
    max_horizon: int = 4,
    safety_floor_eur: float = 25_000.0,
) -> tuple[BacktestReport, list[ForecastPoint], list[RunwayAlert]]:
    """Run strict zero-leakage expanding-window rolling-origin backtest.

    At every origin `origin_idx` from `train_burn_in - 1` to `len(ledger) - 2`:
    - Forecasters receive ONLY `ledger[:origin_idx + 1]` (strictly t <= origin).
    - Forecasts are produced for horizons `h = 1..min(max_horizon, remaining)`.
    """
    if forecasters is None:
        forecasters = get_all_forecasters()

    n = len(ledger)
    if n <= train_burn_in:
        raise ValueError(f"Ledger length ({n}) must exceed train_burn_in ({train_burn_in}).")

    all_points: list[ForecastPoint] = []
    all_alerts: list[RunwayAlert] = []
    metrics_list: list[ModelMetrics] = []
    alerts_summary: dict[str, int] = {}

    for model in forecasters:
        model_points: list[ForecastPoint] = []
        for origin_idx in range(train_burn_in - 1, n - 1):
            history = ledger[: origin_idx + 1]
            remaining = n - 1 - origin_idx
            horizon = min(max_horizon, remaining)
            p50, p10, p90 = model.fit_predict(history, horizon)

            origin_cash = ledger[origin_idx].ending_cash_eur
            cum_p50 = 0.0
            for h_idx in range(horizon):
                h = h_idx + 1
                target_idx = origin_idx + h
                target_row = ledger[target_idx]
                cum_p50 += float(p50[h_idx])
                # Cumulative P10 cash floor scales single-step downside offset by sqrt(h)
                step_downside = float(p10[h_idx] - p50[h_idx])
                pred_cash_p50 = round(origin_cash + cum_p50, 2)
                pred_cash_p10 = round(origin_cash + cum_p50 + step_downside * math.sqrt(h), 2)

                pt = ForecastPoint(
                    model_name=model.name,
                    origin_week_idx=origin_idx,
                    target_week_idx=target_idx,
                    horizon_weeks=h,
                    iso_week=target_row.iso_week,
                    actual_net_eur=target_row.net_cashflow_eur,
                    pred_p50_eur=round(float(p50[h_idx]), 2),
                    pred_p10_eur=round(float(p10[h_idx]), 2),
                    pred_p90_eur=round(float(p90[h_idx]), 2),
                    actual_ending_cash_eur=target_row.ending_cash_eur,
                    pred_ending_cash_p50_eur=pred_cash_p50,
                    pred_ending_cash_p10_eur=pred_cash_p10,
                )
                model_points.append(pt)
                all_points.append(pt)

        # Evaluate 1-week-ahead net cashflow accuracy
        h1 = [p for p in model_points if p.horizon_weeks == 1]
        y_act_1 = np.array([p.actual_net_eur for p in h1], dtype=float)
        y_p50_1 = np.array([p.pred_p50_eur for p in h1], dtype=float)
        y_p10_1 = np.array([p.pred_p10_eur for p in h1], dtype=float)

        mae_1 = float(np.mean(np.abs(y_act_1 - y_p50_1)))
        rmse_1 = float(np.sqrt(np.mean((y_act_1 - y_p50_1) ** 2)))
        wape_1 = float(np.sum(np.abs(y_act_1 - y_p50_1)) / np.sum(np.abs(y_act_1)) * 100.0)
        pb10 = pinball_loss(y_act_1, y_p10_1, q=0.10)
        # Empirical coverage of P10: fraction of actuals >= P10 (ideal ~90%)
        p10_cov = float(np.mean(y_act_1 >= y_p10_1) * 100.0)

        # Evaluate 4-week-ahead cumulative cash accuracy & liquidity crunch alerts
        h4 = [p for p in model_points if p.horizon_weeks == max_horizon]
        cash_mae_4 = float(
            np.mean([abs(p.actual_ending_cash_eur - p.pred_ending_cash_p50_eur) for p in h4])
        )

        tp = fp = fn = tn = 0
        for p in h4:
            actual_crunch = p.actual_ending_cash_eur < safety_floor_eur
            predicted_alert = p.pred_ending_cash_p10_eur < safety_floor_eur
            if actual_crunch and predicted_alert:
                tp += 1
                status = "TRUE_POSITIVE_WARNING"
            elif not actual_crunch and predicted_alert:
                fp += 1
                status = "FALSE_ALARM"
            elif actual_crunch and not predicted_alert:
                fn += 1
                status = "MISSED_CRUNCH"
            else:
                tn += 1
                status = "SAFE_OK"

            if predicted_alert or actual_crunch:
                all_alerts.append(
                    RunwayAlert(
                        iso_week=p.iso_week,
                        target_week_idx=p.target_week_idx,
                        origin_week_idx=p.origin_week_idx,
                        model_name=model.name,
                        predicted_p10_cash_eur=p.pred_ending_cash_p10_eur,
                        actual_ending_cash_eur=p.actual_ending_cash_eur,
                        safety_floor_eur=safety_floor_eur,
                        is_true_crunch=actual_crunch,
                        alert_status=status,
                    )
                )

        total_crunch = tp + fn
        recall = (tp / total_crunch * 100.0) if total_crunch > 0 else 100.0
        precision = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
        far = (fp / (fp + tn) * 100.0) if (fp + tn) > 0 else 0.0
        alerts_summary[model.name] = tp + fp

        metrics_list.append(
            ModelMetrics(
                model_name=model.name,
                display_name=model.display_name,
                horizon_1w_wape_pct=round(wape_1, 2),
                horizon_1w_mae_eur=round(mae_1, 2),
                horizon_1w_rmse_eur=round(rmse_1, 2),
                horizon_4w_cash_mae_eur=round(cash_mae_4, 2),
                pinball_loss_p10_eur=round(pb10, 2),
                p10_empirical_coverage_pct=round(p10_cov, 1),
                crunch_alert_recall_pct=round(recall, 1),
                crunch_alert_precision_pct=round(precision, 1),
                crunch_false_alarm_rate_pct=round(far, 1),
                detected_crunch_weeks=tp,
                total_actual_crunch_weeks=total_crunch,
            )
        )

    initial_cash = round(ledger[0].ending_cash_eur - ledger[0].net_cashflow_eur, 2)
    report = BacktestReport(
        dataset_weeks=n,
        train_burn_in_weeks=train_burn_in,
        test_weeks=n - train_burn_in,
        safety_floor_eur=safety_floor_eur,
        initial_cash_eur=initial_cash,
        models=metrics_list,
        alerts_summary=alerts_summary,
    )
    return report, all_points, all_alerts
