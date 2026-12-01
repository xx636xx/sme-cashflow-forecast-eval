"""Automated test suite verifying zero data leakage, accuracy gains, and CLI outputs."""

from __future__ import annotations

from pathlib import Path

from cashflow_eval.backtest import run_rolling_backtest
from cashflow_eval.cli import main as cli_main
from cashflow_eval.dataset import generate_sme_cashflow_ledger
from cashflow_eval.models import CalendarRidgeQuantileForecaster, get_all_forecasters


def test_zero_future_leakage() -> None:
    """Perturbing future weeks (t > origin) MUST produce bit-identical forecasts at origin."""
    ledger_a = generate_sme_cashflow_ledger(seed=42)
    ledger_b = generate_sme_cashflow_ledger(seed=42)

    origin = 115
    for idx in range(origin + 1, len(ledger_b)):
        ledger_b[idx] = ledger_b[idx].model_copy(
            update={"net_cashflow_eur": ledger_b[idx].net_cashflow_eur + 99_999.0}
        )

    for model in get_all_forecasters():
        p50_a, p10_a, p90_a = model.fit_predict(ledger_a[: origin + 1], horizon=4)
        p50_b, p10_b, p90_b = model.fit_predict(ledger_b[: origin + 1], horizon=4)
        assert (p50_a == p50_b).all()
        assert (p10_a == p10_b).all()
        assert (p90_a == p90_b).all()


def test_calendar_ridge_beats_naive_baseline() -> None:
    """Calendar Ridge must significantly outperform trailing 4W mean on WAPE, MAE, and P10 Pinball."""
    ledger = generate_sme_cashflow_ledger(seed=42)
    report, points, alerts = run_rolling_backtest(ledger, train_burn_in=104, max_horizon=4, safety_floor_eur=25_000.0)

    by_name = {m.model_name: m for m in report.models}
    naive = by_name["trailing_4w_mean"]
    ridge = by_name["calendar_ridge_quantile"]

    assert report.test_weeks == 52
    assert len(points) > 0
    assert ridge.horizon_1w_wape_pct < naive.horizon_1w_wape_pct * 0.45
    assert ridge.horizon_1w_mae_eur < naive.horizon_1w_mae_eur * 0.45
    assert ridge.pinball_loss_p10_eur < naive.pinball_loss_p10_eur * 0.50
    assert ridge.total_actual_crunch_weeks > 0
    assert ridge.crunch_alert_recall_pct >= naive.crunch_alert_recall_pct
    assert len(alerts) > 0


def test_cli_end_to_end(tmp_path: Path) -> None:
    """CLI must execute cleanly and write JSON, CSVs, and PNG chart."""
    out_dir = tmp_path / "outputs"
    chart_path = tmp_path / "dashboard.png"
    code = cli_main(["--out-dir", str(out_dir), "--chart", str(chart_path)])
    assert code == 0
    assert (out_dir / "backtest_report.json").exists()
    assert (out_dir / "weekly_forecasts.csv").exists()
    assert (out_dir / "runway_alerts.csv").exists()
    assert chart_path.exists() and chart_path.stat().st_size > 20_000
