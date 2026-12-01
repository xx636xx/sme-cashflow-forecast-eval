# SME Cashflow Forecast & Liquidity Runway Backtest (`sme-cashflow-forecast-eval`)

> **Problem:** Small and medium businesses rarely fail from lack of annual profit—they hit liquidity crunches when quarterly VAT/IRPF settlements, month-end payroll, and slow B2B collections collide. Standard spreadsheet baselines (trailing 4-week averages) miss calendar cash cliffs and trigger constant false runway alarms.

![SME Weekly Cashflow Backtest Overview](assets/cashflow_backtest_overview.png)

## Key Verified Results (52-Week Strict Rolling-Origin Backtest)

Evaluated on a reproducible 156-week (3-year) synthetic EU/Spanish SME weekly treasury ledger (`104`-week expanding burn-in → `52` out-of-sample test weeks, horizons `h = 1..4` weeks, `€25,000` liquidity safety floor, `16` actual liquidity crunch weeks):

| Model | 1W WAPE (%) | 1W MAE (€) | 4W Cash MAE (€) | P10 Pinball Loss (€) | 4W Crunch Recall | 4W False Alarm Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Trailing 4W Mean** *(SME spreadsheet baseline)* | 110.2% | €8,700 | €16,368 | €2,136 | 100.0% (16/16) | 69.7% |
| **Seasonal Naive (52W)** | 26.6% | €2,099 | €6,762 | €451 | 93.8% (15/16) | 0.0% |
| **Holt-Winters (52W, Additive Damped)** | **17.1%** | **€1,346** | **€3,947** | **€296** | **100.0% (16/16)** | 6.1% |
| **Calendar Ridge + P10/P90** *(interpretable calendar features)* | 19.6% | €1,549 | €4,640 | €370 | **100.0% (16/16)** | **3.0%** |

### Why Both Classical & Feature-Based Models Matter
- **Trailing 4W Mean** averages over payroll/tax spikes and cries wolf on **69.7%** of safe weeks because its residual band is huge.
- **Seasonal Naive (52W)** captures recurring calendar weeks but misses Year-3 working-capital drift, missing 1 of 16 real crunch weeks.
- **Holt-Winters (52W)** achieves the lowest point and downside quantile error (**17.1% WAPE**, **€296 P10 Pinball Loss**, **-84.5% error vs. naive**).
- **Calendar Ridge + P10/P90** models Spanish/EU SME treasury mechanics explicitly (month-end payroll, June/December extra pay, quarterly Modelo 303/111 tax cliffs, Fourier seasonality, and recency weighting), catching **100% of liquidity crunches (16/16)** with **3.0% false alarms** (23× fewer false alarms than the naive baseline).

## Quickstart

```bash
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

pip install -e ".[dev]"

# Run the strict rolling-origin backtest and regenerate outputs + dashboard
python -m cashflow_eval.cli --out-dir outputs --chart assets/cashflow_backtest_overview.png

# Run automated unit, zero-leakage, and end-to-end tests
python -m pytest -v
```

## Architecture & Leakage Safeguards

- **Zero-Leakage Verification (`tests/test_backtest.py`):** Perturbs all future weeks (`t > origin`) by `+€99,999` and asserts bit-identical `P50/P10/P90` predictions at `origin` for every forecaster.
- **Pure NumPy + Pydantic v2:** Zero heavyweight ML runtime dependencies; fast, deterministic execution (`< 1s` full 52-origin rolling backtest + 3/3 pytest suite).
- **Exported Artifacts:**
  - `outputs/backtest_report.json` — Structured Pydantic v2 model comparison report
  - `outputs/weekly_forecasts.csv` — Multi-horizon (`h = 1..4`) rolling `P10/P50/P90` forecasts
  - `outputs/runway_alerts.csv` — 4-week-ahead liquidity crunch alerts vs. actual cash floor breaches
  - `assets/cashflow_backtest_overview.png` — 4-panel executive dashboard

## Author

**Alejandro Montejo de Luna** — MIT License (`LICENSE`).
