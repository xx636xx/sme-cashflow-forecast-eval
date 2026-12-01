"""CLI entrypoint for running SME cashflow backtests and exporting artifacts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from cashflow_eval.backtest import run_rolling_backtest
from cashflow_eval.dataset import generate_sme_cashflow_ledger
from cashflow_eval.plotting import render_backtest_dashboard


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run zero-leakage SME cashflow backtest.")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"), help="Directory for JSON/CSV outputs.")
    parser.add_argument(
        "--chart",
        type=Path,
        default=Path("assets/cashflow_backtest_overview.png"),
        help="Path for the 4-panel executive PNG dashboard.",
    )
    parser.add_argument("--safety-floor", type=float, default=25_000.0, help="Liquidity safety floor in EUR.")
    args = parser.parse_args(argv)

    ledger = generate_sme_cashflow_ledger()
    report, points, alerts = run_rolling_backtest(
        ledger,
        train_burn_in=104,
        max_horizon=4,
        safety_floor_eur=args.safety_floor,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.out_dir / "backtest_report.json"
    report_path.write_text(json.dumps(report.model_dump(), indent=2), encoding="utf-8")

    forecasts_csv = args.out_dir / "weekly_forecasts.csv"
    with forecasts_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(points[0].model_dump().keys()))
        writer.writeheader()
        for pt in points:
            writer.writerow(pt.model_dump())

    alerts_csv = args.out_dir / "runway_alerts.csv"
    if alerts:
        with alerts_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(alerts[0].model_dump().keys()))
            writer.writeheader()
            for al in alerts:
                writer.writerow(al.model_dump())

    render_backtest_dashboard(report, points, args.chart)

    print(f"SME Cashflow Backtest Complete ({report.dataset_weeks} weeks, {report.test_weeks} OOS test weeks)")
    print(f"Safety floor: EUR {report.safety_floor_eur:,.0f}")
    for m in report.models:
        print(
            f"  - {m.display_name:24s} | 1W WAPE: {m.horizon_1w_wape_pct:5.1f}% | "
            f"1W MAE: EUR {m.horizon_1w_mae_eur:7,.0f} | 4W Cash MAE: EUR {m.horizon_4w_cash_mae_eur:7,.0f} | "
            f"P10 Pinball: EUR {m.pinball_loss_p10_eur:6,.0f} | "
            f"Crunch Recall: {m.crunch_alert_recall_pct:5.1f}% ({m.detected_crunch_weeks}/{m.total_actual_crunch_weeks}) | "
            f"FAR: {m.crunch_false_alarm_rate_pct:4.1f}%"
        )
    print(f"Artifacts written to: {args.out_dir} and {args.chart}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
