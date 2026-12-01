"""Deterministic synthetic 156-week (3-year) EU/Spanish SME weekly treasury ledger."""

from __future__ import annotations

import math
import numpy as np

from cashflow_eval.schemas import WeeklyCashflowRow

# Spanish SME quarterly VAT (Modelo 303) / IRPF (Modelo 111) settlement weeks:
# Late Jan (W03), Late Apr (W16), Late Jul (W29), Late Oct (W42)
QUARTERLY_TAX_WEEKS = frozenset({3, 16, 29, 42})

# Month-end payroll weeks (roughly every 4th week across 52-week calendar)
MONTH_END_PAYROLL_WEEKS = frozenset({4, 8, 13, 17, 21, 26, 30, 34, 39, 43, 47, 52})

# Spanish statutory extra-pay weeks (paga extra in June W26 & December W51)
EXTRA_PAY_WEEKS = frozenset({26, 51})


def generate_sme_cashflow_ledger(
    n_weeks: int = 156,
    initial_cash_eur: float = 52_000.0,
    seed: int = 42,
) -> list[WeeklyCashflowRow]:
    """Generate a realistic 3-year SME weekly cashflow dataset.

    Captures key drivers of real SME treasury volatility:
    - Annual demand seasonality (strong Q2/Q4, softer August/January)
    - Gradual business growth + Year-3 working-capital receivable pressure
    - Month-end payroll spikes and June/December extra-pay obligations
    - Quarterly VAT/IRPF tax cliffs (weeks 3, 16, 29, 42)
    - Mild heteroscedastic B2B collection noise
    """
    rng = np.random.default_rng(seed)
    rows: list[WeeklyCashflowRow] = []
    cash = initial_cash_eur
    prev_noise = 0.0

    for t in range(n_weeks):
        year = 2023 + (t // 52)
        woy = (t % 52) + 1
        iso_week = f"{year}-W{woy:02d}"

        is_payroll = woy in MONTH_END_PAYROLL_WEEKS
        is_extra = woy in EXTRA_PAY_WEEKS
        is_tax = woy in QUARTERLY_TAX_WEEKS

        # Annual revenue seasonality via 2 Fourier harmonics
        angle = 2.0 * math.pi * (woy / 52.0)
        seasonal_inflow = (
            4_800.0 * math.sin(angle - 0.7)
            + 2_400.0 * math.cos(2.0 * angle + 0.3)
        )
        # Mild August holiday dip (weeks 32-34)
        august_dip = -4_500.0 if woy in (32, 33, 34) else 0.0

        # Steady revenue growth over 3 years, with Year-3 B2B collection drag
        growth = 45.0 * t
        ar_drag = -1_850.0 if t >= 104 else 0.0

        # Autocorrelated collection noise
        eps = float(rng.normal(0.0, 1_150.0))
        ar_noise = 0.35 * prev_noise + eps
        prev_noise = ar_noise

        inflows = max(
            8_000.0,
            23_400.0 + growth + seasonal_inflow + august_dip + ar_drag + ar_noise,
        )

        # Operating outflows: base suppliers/cloud/rent + payroll + extra pay + quarterly tax
        supplier_base = 16_950.0 + 44.0 * t + 1_100.0 * math.sin(angle - 0.5)
        payroll = 19_500.0 if is_payroll else 0.0
        extra_pay = 12_800.0 if is_extra else 0.0
        quarterly_tax = 16_200.0 if is_tax else 0.0
        outflow_noise = float(rng.normal(0.0, 620.0))

        outflows = max(
            5_000.0,
            supplier_base + payroll + extra_pay + quarterly_tax + outflow_noise,
        )

        net = round(inflows - outflows, 2)
        cash = round(cash + net, 2)

        rows.append(
            WeeklyCashflowRow(
                week_idx=t,
                iso_week=iso_week,
                year=year,
                week_of_year=woy,
                is_month_end_payroll=is_payroll,
                is_extra_pay_week=is_extra,
                is_quarterly_tax_week=is_tax,
                inflows_eur=round(inflows, 2),
                outflows_eur=round(outflows, 2),
                net_cashflow_eur=net,
                ending_cash_eur=cash,
            )
        )

    return rows
