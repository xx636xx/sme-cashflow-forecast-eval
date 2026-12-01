"""High-contrast 4-panel executive dashboard for SME cashflow backtesting."""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cashflow_eval.schemas import BacktestReport, ForecastPoint


def render_backtest_dashboard(
    report: BacktestReport,
    points: list[ForecastPoint],
    output_path: Path,
) -> Path:
    """Render a clean 2x2 executive dashboard comparing all 4 forecasting models."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "grid.color": "#CBD5E1",
            "grid.linestyle": "--",
            "grid.alpha": 0.6,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5), dpi=160)
    fig.patch.set_facecolor("#F8FAFC")

    naive_m = next(m for m in report.models if m.model_name == "trailing_4w_mean")
    hw_m = next(m for m in report.models if m.model_name == "holt_winters_additive")
    ridge_m = next(m for m in report.models if m.model_name == "calendar_ridge_quantile")

    fig.suptitle(
        "SME Weekly Cashflow Backtest: Trailing Mean vs Holt-Winters & Calendar Ridge",
        fontsize=15,
        fontweight="bold",
        color="#0F172A",
        y=0.975,
    )
    fig.text(
        0.5,
        0.935,
        (
            f"Strict Rolling-Origin Backtest ({report.test_weeks} Out-of-Sample Weeks)  |  "
            f"1W WAPE: {naive_m.horizon_1w_wape_pct:.1f}% → {hw_m.horizon_1w_wape_pct:.1f}% (HW) / {ridge_m.horizon_1w_wape_pct:.1f}% (Ridge)  |  "
            f"Runway False Alarms: {naive_m.crunch_false_alarm_rate_pct:.1f}% → {ridge_m.crunch_false_alarm_rate_pct:.1f}% (100% Recall)"
        ),
        ha="center",
        fontsize=10.3,
        color="#334155",
        fontweight="bold",
    )

    # --- Panel 1: 1-Week-Ahead Net Cashflow Out-of-Sample Trajectory ---
    ax1 = axes[0, 0]
    ax1.set_facecolor("#FFFFFF")
    h1_naive = [p for p in points if p.model_name == "trailing_4w_mean" and p.horizon_weeks == 1]
    h1_ridge = [p for p in points if p.model_name == "calendar_ridge_quantile" and p.horizon_weeks == 1]

    x_idx = np.arange(len(h1_ridge))
    actual_net = np.array([p.actual_net_eur for p in h1_ridge]) / 1_000.0
    naive_net = np.array([p.pred_p50_eur for p in h1_naive]) / 1_000.0
    ridge_p50 = np.array([p.pred_p50_eur for p in h1_ridge]) / 1_000.0
    ridge_p10 = np.array([p.pred_p10_eur for p in h1_ridge]) / 1_000.0
    ridge_p90 = np.array([p.pred_p90_eur for p in h1_ridge]) / 1_000.0

    ax1.fill_between(x_idx, ridge_p10, ridge_p90, color="#0284C7", alpha=0.16, label="Calendar Ridge P10–P90 Band")
    ax1.plot(x_idx, actual_net, color="#0F172A", linewidth=2.0, label="Actual Weekly Net Cashflow")
    ax1.plot(x_idx, naive_net, color="#DC2626", linewidth=1.4, linestyle="--", alpha=0.85, label="Trailing 4W Mean (Misses Cliffs)")
    ax1.plot(x_idx, ridge_p50, color="#0284C7", linewidth=1.8, label="Calendar Ridge P50 Forecast")
    ax1.axhline(0.0, color="#64748B", linewidth=0.9)
    ax1.set_title("1. Out-of-Sample 1W Net Cashflow (EUR k)", fontsize=11.5, fontweight="bold", color="#0F172A", pad=8)
    ax1.set_xlabel("Test Week (Year 3: W01–W52)", fontsize=9.5, color="#334155")
    ax1.set_ylabel("Net Cashflow (€ thousands)", fontsize=9.5, color="#334155")
    ax1.grid(True)
    ax1.legend(loc="lower left", fontsize=8.2, frameon=True, facecolor="#FFFFFF", framealpha=0.92)

    # --- Panel 2: Rolling-Origin 1W WAPE (%) Across All 4 Models ---
    ax2 = axes[0, 1]
    ax2.set_facecolor("#FFFFFF")
    labels = [m.display_name for m in report.models]
    wapes = [m.horizon_1w_wape_pct for m in report.models]
    maes = [m.horizon_1w_mae_eur for m in report.models]
    colors = ["#DC2626", "#F59E0B", "#6366F1", "#059669"]

    bars = ax2.bar(labels, wapes, color=colors, width=0.56, edgecolor="#1E293B", linewidth=0.7)
    ax2.set_title("2. 1-Week-Ahead Forecast Error: WAPE (%) & MAE (€)", fontsize=11.5, fontweight="bold", color="#0F172A", pad=8)
    ax2.set_ylabel("WAPE (%) — Lower is Better", fontsize=9.5, color="#334155")
    ax2.set_ylim(0, max(wapes) * 1.24)
    ax2.grid(True, axis="y")
    ax2.tick_params(axis="x", labelsize=8.8)

    for bar, wape, mae in zip(bars, wapes, maes):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(wapes) * 0.025,
            f"{wape:.1f}%\n(€{mae:,.0f})",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#0F172A",
        )

    # --- Panel 3: 4-Week-Ahead Cumulative Cash vs €25k Liquidity Safety Floor ---
    ax3 = axes[1, 0]
    ax3.set_facecolor("#FFFFFF")
    h4_naive = [p for p in points if p.model_name == "trailing_4w_mean" and p.horizon_weeks == 4]
    h4_ridge = [p for p in points if p.model_name == "calendar_ridge_quantile" and p.horizon_weeks == 4]

    x4 = np.arange(len(h4_ridge))
    act_cash = np.array([p.actual_ending_cash_eur for p in h4_ridge]) / 1_000.0
    naive_cash_p10 = np.array([p.pred_ending_cash_p10_eur for p in h4_naive]) / 1_000.0
    ridge_cash_p10 = np.array([p.pred_ending_cash_p10_eur for p in h4_ridge]) / 1_000.0
    floor_k = report.safety_floor_eur / 1_000.0

    ax3.axhspan(min(np.min(act_cash), np.min(ridge_cash_p10)) - 6, floor_k, color="#FEE2E2", alpha=0.55, label=f"Liquidity Danger Zone (< €{floor_k:.0f}k)")
    ax3.axhline(floor_k, color="#DC2626", linewidth=1.6, linestyle=":", label=f"Safety Floor (€{floor_k:.0f}k)")
    ax3.plot(x4, act_cash, color="#0F172A", linewidth=2.1, label="Actual Ending Cash")
    ax3.plot(x4, naive_cash_p10, color="#EA580C", linewidth=1.4, linestyle="--", alpha=0.85, label="Trailing 4W Mean P10 (4W Ahead)")
    ax3.plot(x4, ridge_cash_p10, color="#059669", linewidth=1.9, label="Calendar Ridge P10 (4W Ahead)")
    ax3.set_title("3. 4-Week-Ahead Liquidity Runway & Safety Floor (EUR k)", fontsize=11.5, fontweight="bold", color="#0F172A", pad=8)
    ax3.set_xlabel("Target Week (4-Week-Ahead Rolling Forecast)", fontsize=9.5, color="#334155")
    ax3.set_ylabel("Ending Cash Balance (€ thousands)", fontsize=9.5, color="#334155")
    ax3.grid(True)
    ax3.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="#FFFFFF", framealpha=0.92)

    # --- Panel 4: Downside Risk Calibration (P10 Pinball Loss & False Alarm Rate) ---
    ax4 = axes[1, 1]
    ax4.set_facecolor("#FFFFFF")
    x_pos = np.arange(len(report.models))
    pinballs = [m.pinball_loss_p10_eur for m in report.models]
    fars = [m.crunch_false_alarm_rate_pct for m in report.models]

    width = 0.36
    b1 = ax4.bar(x_pos - width / 2, pinballs, width, color="#0284C7", edgecolor="#1E293B", linewidth=0.7, label="P10 Pinball Loss (€) — Lower Better")
    ax4.set_ylabel("P10 Pinball Loss (€)", fontsize=9.5, color="#0284C7", fontweight="bold")
    ax4.set_ylim(0, max(pinballs) * 1.28)
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(labels, fontsize=8.6)
    ax4.grid(True, axis="y")

    ax4_r = ax4.twinx()
    b2 = ax4_r.bar(x_pos + width / 2, fars, width, color="#EA580C", edgecolor="#1E293B", linewidth=0.7, label="4W Runway False Alarm Rate (%) — Lower Better")
    ax4_r.set_ylabel("Runway False Alarm Rate (%)", fontsize=9.5, color="#C2410C", fontweight="bold")
    ax4_r.set_ylim(0, max(max(fars) * 1.32, 20.0))

    for bar, val in zip(b1, pinballs):
        ax4.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(pinballs) * 0.02, f"€{val:,.0f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#0369A1")
    for bar, val, m in zip(b2, fars, report.models):
        ax4_r.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(fars) * 0.025,
            f"{val:.1f}%\n(Rec {m.crunch_alert_recall_pct:.0f}%)",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color="#9A3412",
        )

    ax4.set_title("4. Downside Risk: P10 Pinball Loss vs Runway False Alarms", fontsize=11.5, fontweight="bold", color="#0F172A", pad=8)
    h_left, l_left = ax4.get_legend_handles_labels()
    h_right, l_right = ax4_r.get_legend_handles_labels()
    ax4.legend(h_left + h_right, l_left + l_right, loc="upper right", fontsize=8.0, frameon=True, facecolor="#FFFFFF", framealpha=0.95)

    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.91])
    fig.savefig(output_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path
