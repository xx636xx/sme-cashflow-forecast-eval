"""Zero-leakage weekly cashflow forecasters (pure NumPy)."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
import numpy as np

from cashflow_eval.dataset import (
    EXTRA_PAY_WEEKS,
    MONTH_END_PAYROLL_WEEKS,
    QUARTERLY_TAX_WEEKS,
)
from cashflow_eval.schemas import WeeklyCashflowRow


class BaseForecaster(ABC):
    name: str
    display_name: str

    @abstractmethod
    def fit_predict(
        self,
        history: list[WeeklyCashflowRow],
        horizon: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Train strictly on `history` (t <= origin) and return (p50, p10, p90) arrays of length `horizon`."""


def _empirical_quantile_offsets(residuals: np.ndarray) -> tuple[float, float]:
    """Return signed (q10, q90) residual offsets for asymmetric downside calibration."""
    if len(residuals) < 8:
        return -4_000.0, 4_000.0
    q10 = float(np.quantile(residuals, 0.10))
    q90 = float(np.quantile(residuals, 0.90))
    return q10, q90


class Trailing4WMeanForecaster(BaseForecaster):
    """Common SME spreadsheet baseline: trailing 4-week average."""

    name = "trailing_4w_mean"
    display_name = "Trailing 4W Mean"

    def fit_predict(
        self,
        history: list[WeeklyCashflowRow],
        horizon: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y = np.array([r.net_cashflow_eur for r in history], dtype=float)
        # In-sample 1-step residuals for empirical P10/P90
        preds_hist = np.array([np.mean(y[max(0, i - 4):i]) for i in range(4, len(y))], dtype=float)
        residuals = y[4:] - preds_hist
        q10, q90 = _empirical_quantile_offsets(residuals)

        mean_4w = float(np.mean(y[-4:]))
        p50 = np.full(horizon, mean_4w, dtype=float)
        return p50, p50 + q10, p50 + q90


class SeasonalNaive52WForecaster(BaseForecaster):
    """Same ISO week last year (captures calendar spikes, misses recent drift)."""

    name = "seasonal_naive_52w"
    display_name = "Seasonal Naive (52W)"

    def fit_predict(
        self,
        history: list[WeeklyCashflowRow],
        horizon: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y = np.array([r.net_cashflow_eur for r in history], dtype=float)
        residuals = y[52:] - y[:-52]
        q10, q90 = _empirical_quantile_offsets(residuals)

        n = len(y)
        p50 = np.array([y[n + h - 52] for h in range(horizon)], dtype=float)
        return p50, p50 + q10, p50 + q90


class HoltWintersAdditiveForecaster(BaseForecaster):
    """Pure-NumPy additive Holt-Winters with 52-week seasonality and damped trend."""

    name = "holt_winters_additive"
    display_name = "Holt-Winters (52W)"

    def __init__(self, alpha: float = 0.22, beta: float = 0.05, gamma: float = 0.35, phi: float = 0.90) -> None:
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.phi = phi

    def fit_predict(
        self,
        history: list[WeeklyCashflowRow],
        horizon: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y = np.array([r.net_cashflow_eur for r in history], dtype=float)
        period = 52
        level = float(np.mean(y[:period]))
        trend = float((np.mean(y[period : 2 * period]) - np.mean(y[:period])) / period) if len(y) >= 2 * period else 0.0
        season = [float(y[i] - level) for i in range(period)]

        residuals: list[float] = []
        for t in range(period, len(y)):
            s_idx = t % period
            fitted = level + self.phi * trend + season[s_idx]
            residuals.append(float(y[t] - fitted))
            prev_level = level
            level = self.alpha * (y[t] - season[s_idx]) + (1.0 - self.alpha) * (level + self.phi * trend)
            trend = self.beta * (level - prev_level) + (1.0 - self.beta) * self.phi * trend
            season[s_idx] = self.gamma * (y[t] - level) + (1.0 - self.gamma) * season[s_idx]

        q10, q90 = _empirical_quantile_offsets(np.array(residuals, dtype=float))

        p50 = np.zeros(horizon, dtype=float)
        phi_sum = 0.0
        for h in range(1, horizon + 1):
            phi_sum += self.phi ** h
            s_idx = (len(y) + h - 1) % period
            p50[h - 1] = level + phi_sum * trend + season[s_idx]

        return p50, p50 + q10, p50 + q90


def _calendar_features(week_idx: int, woy: int, y_lag1: float, y_lag52: float, recent_level: float) -> np.ndarray:
    """Deterministic feature vector known strictly prior to target week."""
    angle = 2.0 * math.pi * (woy / 52.0)
    return np.array(
        [
            1.0,  # intercept
            week_idx / 156.0,  # scaled time trend
            1.0 if woy in MONTH_END_PAYROLL_WEEKS else 0.0,
            1.0 if woy in EXTRA_PAY_WEEKS else 0.0,
            1.0 if woy in QUARTERLY_TAX_WEEKS else 0.0,
            1.0 if woy in (32, 33, 34) else 0.0,  # August slowdown
            math.sin(angle),
            math.cos(angle),
            math.sin(2.0 * angle),
            math.cos(2.0 * angle),
            y_lag1 / 10_000.0,
            y_lag52 / 10_000.0,
            recent_level / 10_000.0,
        ],
        dtype=float,
    )


class CalendarRidgeQuantileForecaster(BaseForecaster):
    """Pure-NumPy L2-Ridge regression on SME calendar mechanics + conformal P10/P90 intervals."""

    name = "calendar_ridge_quantile"
    display_name = "Calendar Ridge + P10/P90"

    def __init__(self, l2_alpha: float = 0.25, recency_decay: float = 0.985) -> None:
        self.l2_alpha = l2_alpha
        self.recency_decay = recency_decay

    def fit_predict(
        self,
        history: list[WeeklyCashflowRow],
        horizon: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y = np.array([r.net_cashflow_eur for r in history], dtype=float)
        n = len(history)

        X_rows: list[np.ndarray] = []
        y_rows: list[float] = []
        weights: list[float] = []

        # Start at t=52 so lag52 is strictly historical
        for t in range(52, n):
            row = history[t]
            recent_lvl = float(np.mean(y[max(0, t - 12) : t]))
            X_rows.append(_calendar_features(row.week_idx, row.week_of_year, y[t - 1], y[t - 52], recent_lvl))
            y_rows.append(y[t])
            # Exponential recency weighting adapts quickly to working-capital regime shifts
            weights.append(self.recency_decay ** (n - 1 - t))

        X = np.vstack(X_rows)
        y_vec = np.array(y_rows, dtype=float)
        w = np.array(weights, dtype=float)

        # Weighted Ridge closed-form: (X^T W X + alpha * I_reg)^(-1) X^T W y
        Xw = X * w[:, None]
        reg = np.eye(X.shape[1], dtype=float) * self.l2_alpha
        reg[0, 0] = 0.0  # do not regularize intercept
        beta = np.linalg.solve(Xw.T @ X + reg, Xw.T @ y_vec)

        # Residual calibration using recent 36 weeks of 1-step residuals
        preds_fit = X @ beta
        residuals = y_vec[-36:] - preds_fit[-36:]
        q10, q90 = _empirical_quantile_offsets(residuals)

        # Recursive multi-step forecast (strictly causal: uses predicted lag1 for h >= 2)
        p50 = np.zeros(horizon, dtype=float)
        p10 = np.zeros(horizon, dtype=float)
        p90 = np.zeros(horizon, dtype=float)
        prev_y = float(y[-1])
        recent_lvl_now = float(np.mean(y[-12:]))

        for h in range(horizon):
            future_idx = n + h
            future_woy = (future_idx % 52) + 1
            lag52 = float(y[future_idx - 52])
            feat = _calendar_features(future_idx, future_woy, prev_y, lag52, recent_lvl_now)
            pred = float(feat @ beta)
            scale = math.sqrt(1.0 + 0.12 * h)
            p50[h] = pred
            p10[h] = pred + q10 * scale
            p90[h] = pred + q90 * scale
            prev_y = pred

        return p50, p10, p90


def get_all_forecasters() -> list[BaseForecaster]:
    return [
        Trailing4WMeanForecaster(),
        SeasonalNaive52WForecaster(),
        HoltWintersAdditiveForecaster(),
        CalendarRidgeQuantileForecaster(),
    ]
