"""Four-week night demand forecast (Bonus B) with backtest validation
and 80% / 95% prediction intervals.

Models evaluated on a 14-day holdout (Weeks 15-16):
1. Seasonal Naive (same weekday from prior week)
2. Exponential Smoothing (Holt-Winters additive weekly seasonality, damped trend)
3. Linear trend + weekday dummies (OLS)

We also forecast the steady-state **control-only scaled (no free-delivery)**
demand trajectory to avoid baking the decaying Week 9-10 promo spike into
post-experiment capacity planning.
"""

from __future__ import annotations

import json
from typing import Dict

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from src.config import DASHBOARD_AGG_DIR, OUTPUTS_DIR


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    mape = float(np.mean(np.abs(err / np.maximum(y_true, 1e-6))) * 100.0)
    return {"mae": round(mae, 2), "rmse": round(rmse, 2), "mape_pct": round(mape, 2)}


def _fit_hw_forecast(series: pd.Series, steps: int) -> tuple[np.ndarray, float]:
    model = ExponentialSmoothing(
        series.astype(float),
        trend="add",
        damped_trend=True,
        seasonal="add",
        seasonal_periods=7,
        initialization_method="estimated",
    ).fit(optimized=True)
    pred = np.asarray(model.forecast(steps), dtype=float)
    resid_std = float(np.std(model.resid, ddof=1))
    return pred, resid_std


def _fit_ols_dow_forecast(series: pd.Series, steps: int) -> tuple[np.ndarray, float]:
    n = len(series)
    t = np.arange(n, dtype=float)
    dow = pd.get_dummies(series.index.dayofweek, drop_first=True, dtype=float).to_numpy()
    X = np.column_stack([np.ones(n), t, dow])
    y = series.to_numpy(dtype=float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid_std = float(np.std(y - X @ beta, ddof=X.shape[1]))

    fut_dates = pd.date_range(series.index[-1] + pd.Timedelta(days=1), periods=steps, freq="D")
    t_f = np.arange(n, n + steps, dtype=float)
    dow_cols = pd.get_dummies(series.index.dayofweek, drop_first=True, dtype=float).columns
    dow_f = pd.get_dummies(fut_dates.dayofweek, dtype=float).reindex(columns=dow_cols, fill_value=0.0).to_numpy()
    X_f = np.column_stack([np.ones(steps), t_f, dow_f])
    pred = X_f @ beta
    return pred, resid_std


def run_forecast() -> Dict:
    daily = pd.read_parquet(DASHBOARD_AGG_DIR / "daily_cube.parquet")
    dn = daily[(daily["since_launch"] == 1) & (daily["is_night"] == 1)].copy()
    dn["date"] = pd.to_datetime(dn["date_ist"])

    # Aggregate total daily night orders (56 days: 2026-09-28 to 2026-11-22)
    total_ts = dn.groupby("date")["orders"].sum().asfreq("D").fillna(0.0)

    # Also build control-only scaled series (steady-state without free delivery promo)
    users = pd.read_parquet(DASHBOARD_AGG_DIR / "user_summary.parquet")
    n_tot = len(users)
    n_ctrl = int((users["experiment_group"] == "control").sum())
    ctrl_scale = n_tot / n_ctrl
    ctrl_ts = (
        dn[dn["experiment_group"] == "control"]
        .groupby("date")["orders"]
        .sum()
        .reindex(total_ts.index, fill_value=0.0)
        * ctrl_scale
    )

    # 14-day backtest on total_ts (train: 42 days Wks 9-14, test: 14 days Wks 15-16)
    train, test = total_ts.iloc[:-14], total_ts.iloc[-14:]
    snaive_pred = np.tile(train.iloc[-7:].to_numpy(dtype=float), 2)
    hw_bt_pred, _ = _fit_hw_forecast(train, 14)
    ols_bt_pred, _ = _fit_ols_dow_forecast(train, 14)

    bt_scores = {
        "Seasonal Naive (7-day lag)": _metrics(test.to_numpy(dtype=float), snaive_pred),
        "Damped Holt-Winters (weekly)": _metrics(test.to_numpy(dtype=float), hw_bt_pred),
        "OLS Trend + Day-of-Week": _metrics(test.to_numpy(dtype=float), ols_bt_pred),
    }

    # Select best model by RMSE on holdout
    best_model_name = min(bt_scores, key=lambda k: bt_scores[k]["rmse"])

    horizon = 28
    fut_dates = pd.date_range(total_ts.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")

    if best_model_name == "Damped Holt-Winters (weekly)":
        fc_total, resid_std = _fit_hw_forecast(total_ts, horizon)
        fc_ctrl, ctrl_std = _fit_hw_forecast(ctrl_ts, horizon)
    elif best_model_name == "OLS Trend + Day-of-Week":
        fc_total, resid_std = _fit_ols_dow_forecast(total_ts, horizon)
        fc_ctrl, ctrl_std = _fit_ols_dow_forecast(ctrl_ts, horizon)
    else:
        fc_total = np.tile(total_ts.iloc[-7:].to_numpy(dtype=float), 4)
        resid_std = float(np.std(total_ts.diff(7).dropna(), ddof=1))
        fc_ctrl = np.tile(ctrl_ts.iloc[-7:].to_numpy(dtype=float), 4)
        ctrl_std = float(np.std(ctrl_ts.diff(7).dropna(), ddof=1))

    # Expanding horizon uncertainty factor (sqrt of lead week)
    h_idx = np.arange(1, horizon + 1, dtype=float)
    se_h = resid_std * np.sqrt(1.0 + 0.04 * (h_idx - 1))
    ctrl_se_h = ctrl_std * np.sqrt(1.0 + 0.04 * (h_idx - 1))

    hist_df = pd.DataFrame(
        {
            "date_ist": total_ts.index.strftime("%Y-%m-%d"),
            "week": ((total_ts.index - pd.Timestamp("2026-08-03")).days // 7) + 1,
            "series_type": "actual",
            "forecast_orders": np.nan,
            "actual_orders": total_ts.to_numpy(dtype=float),
            "control_scaled_orders": ctrl_ts.to_numpy(dtype=float),
            "ci80_low": np.nan,
            "ci80_high": np.nan,
            "ci95_low": np.nan,
            "ci95_high": np.nan,
            "ctrl_forecast_orders": np.nan,
        }
    )

    fc_df = pd.DataFrame(
        {
            "date_ist": fut_dates.strftime("%Y-%m-%d"),
            "week": ((fut_dates - pd.Timestamp("2026-08-03")).days // 7) + 1,
            "series_type": "forecast",
            "forecast_orders": np.round(fc_total, 1),
            "actual_orders": np.nan,
            "control_scaled_orders": np.nan,
            "ci80_low": np.round(np.maximum(0, fc_total - 1.2816 * se_h), 1),
            "ci80_high": np.round(fc_total + 1.2816 * se_h, 1),
            "ci95_low": np.round(np.maximum(0, fc_total - 1.96 * se_h), 1),
            "ci95_high": np.round(fc_total + 1.96 * se_h, 1),
            "ctrl_forecast_orders": np.round(fc_ctrl, 1),
            "ctrl_ci95_low": np.round(np.maximum(0, fc_ctrl - 1.96 * ctrl_se_h), 1),
            "ctrl_ci95_high": np.round(fc_ctrl + 1.96 * ctrl_se_h, 1),
        }
    )

    combined = pd.concat([hist_df, fc_df], ignore_index=True)
    combined.to_csv(OUTPUTS_DIR / "forecast_4w.csv", index=False)

    # Weekly summary for executive reporting
    wk_fc = (
        fc_df.groupby("week", as_index=False)
        .agg(
            forecast_orders=("forecast_orders", "sum"),
            ci80_low=("ci80_low", "sum"),
            ci80_high=("ci80_high", "sum"),
            ci95_low=("ci95_low", "sum"),
            ci95_high=("ci95_high", "sum"),
            ctrl_forecast_orders=("ctrl_forecast_orders", "sum"),
        )
    )
    wk_fc["start_date"] = fc_df.groupby("week")["date_ist"].min().values
    wk_fc["end_date"] = fc_df.groupby("week")["date_ist"].max().values

    # Check if forecast volume reaches overall breakeven (37.1 orders/store-night = 4,155/week at ₹25 fee)
    wk_fc["orders_per_store_night"] = (wk_fc["forecast_orders"] / (16 * 7)).round(2)

    summary = {
        "selected_model": best_model_name,
        "backtest_window": "Weeks 15-16 (14-day holdout)",
        "backtest_metrics": bt_scores,
        "historical_total_8w": int(total_ts.sum()),
        "last_4w_actual_orders": int(total_ts.iloc[-28:].sum()),
        "next_4w_forecast_total": round(float(fc_df["forecast_orders"].sum()), 0),
        "next_4w_forecast_ci95": [
            round(float(fc_df["ci95_low"].sum()), 0),
            round(float(fc_df["ci95_high"].sum()), 0),
        ],
        "next_4w_control_scaled_forecast": round(float(fc_df["ctrl_forecast_orders"].sum()), 0),
        "weekly_forecast": wk_fc.round(1).to_dict(orient="records"),
        "note": "Daily uncertainty intervals are summed conservatively for weekly totals; actual weekly error scales closer to sqrt(7) than 7.",
    }
    with open(OUTPUTS_DIR / "forecast_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    fc = run_forecast()
    print(json.dumps(fc, indent=2))
