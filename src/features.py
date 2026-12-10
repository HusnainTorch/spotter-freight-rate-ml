"""Data loading, cleaning and feature engineering for the freight rate model.

Everything here is stateless except the market calendar, which summarises the
daily market_index series (a feature that is available for every date we have
to predict, including the validation period).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CALENDAR_START = pd.Timestamp("2025-01-01")
WEIGHT_CAP = 47_500.0
REGIME_JUMP = 0.05  # a >5% day-to-day move in the de-seasonalised index starts a new regime
EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]


def load_csv(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["date"] = pd.to_datetime(frame["date"])
    return frame


def build_city_lookup(*frames: pd.DataFrame) -> pd.DataFrame:
    """City -> (lat, lon). Coordinates are constant per city in the data."""
    parts = []
    for frame in frames:
        if "pickup_lat" not in frame.columns:
            continue
        parts.append(frame[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1))
        parts.append(frame[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1))
    return pd.concat(parts).groupby("city")[["lat", "lon"]].first()


def build_market_calendar(*frames: pd.DataFrame, fit_until: pd.Timestamp | None = None) -> pd.DataFrame:
    """Split the daily market_index into a slow 'level' and a weekday cycle.

    mi_day    : median market_index of all loads on that date (robust to row noise)
    week_fac  : multiplicative weekday factor, estimated only on dates <= fit_until
    mi_level  : mi_day / week_fac, i.e. the de-seasonalised market level
    mi_jump   : cumulative size of sudden regime jumps in the log level
    """
    rows = pd.concat([f[["date", "market_index"]] for f in frames if "market_index" in f.columns])
    mi_day = rows.groupby("date")["market_index"].median()
    mi_day = mi_day.reindex(pd.date_range(mi_day.index.min(), mi_day.index.max(), freq="D")).interpolate()

    history = mi_day if fit_until is None else mi_day[mi_day.index <= fit_until]
    ratio = history / history.rolling(7, center=True).mean()
    week_fac = ratio.groupby(ratio.index.dayofweek).mean()
    week_fac = week_fac / week_fac.mean()

    calendar = pd.DataFrame({"mi_day": mi_day})
    calendar["week_fac"] = calendar.index.dayofweek.map(week_fac)
    calendar["mi_level"] = calendar["mi_day"] / calendar["week_fac"]

    # The level moves in regimes: long calm stretches separated by sudden jumps
    # (three in the training period). Prices react about twice as strongly to a
    # jump as to ordinary index movement, so the running sum of jumps is kept as
    # its own feature.
    step = np.log(calendar["mi_level"]).diff().fillna(0.0)
    is_jump = step.abs() > REGIME_JUMP
    calendar["mi_jump"] = step.where(is_jump, 0.0).cumsum()
    return calendar


def haversine_miles(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(a))


def make_features(frame: pd.DataFrame, calendar: pd.DataFrame, cities: pd.DataFrame) -> pd.DataFrame:
    """Turn raw load rows into model features. Works for train, validation and
    the December chart rows (which have no market_index or coordinates)."""
    out = pd.DataFrame(index=frame.index)
    date = pd.to_datetime(frame["date"])

    # --- load attributes -------------------------------------------------
    out["pickup"] = frame["pickup"].astype(str).str.strip()
    out["delivery"] = frame["delivery"].astype(str).str.strip()
    out["lane"] = out["pickup"] + " > " + out["delivery"]
    out["equipment"] = frame["equipment"].astype(str).str.strip()
    out["distance"] = frame["distance"].astype(float)
    out["log_distance"] = np.log(out["distance"])

    # Negative weights are sign flips (same magnitude distribution, no effect on
    # price), so take the absolute value. Missing stays NaN: the model imputes it.
    weight = frame["weight"].astype(float).abs()
    out["weight"] = weight
    out["weight_missing"] = weight.isna().astype(float)
    out["weight_capped"] = (weight >= WEIGHT_CAP).astype(float)

    # --- geography (looked up by city so it also works for the chart rows) --
    for side in ("pickup", "delivery"):
        out[f"{side}_lat"] = out[side].map(cities["lat"])
        out[f"{side}_lon"] = out[side].map(cities["lon"])
    straight = haversine_miles(out["pickup_lat"], out["pickup_lon"], out["delivery_lat"], out["delivery_lon"])
    out["circuity"] = np.clip(out["distance"] / np.maximum(straight, 50.0), 0.8, 2.0)

    # --- market ----------------------------------------------------------
    mi_day = date.map(calendar["mi_day"])
    mi_row = frame["market_index"].astype(float) if "market_index" in frame.columns else pd.Series(np.nan, index=frame.index)
    mi_row = mi_row.fillna(mi_day)  # missing market_index -> that day's median
    out["mi_dev"] = np.log(mi_row / mi_day)  # load-specific deviation from the day
    out["mi_jump"] = date.map(calendar["mi_jump"])
    # Ordinary index movement (weekday cycle, slow drift, load deviation): the
    # log index with the jumps taken out. One coefficient covers all of it.
    out["log_mi_ex_jump"] = np.log(mi_row) - out["mi_jump"]

    # --- time ------------------------------------------------------------
    out["t_years"] = (date - CALENDAR_START).dt.days / 365.0  # linear trend, extrapolates
    quarter = date.dt.to_period("Q")
    q_start = quarter.dt.start_time
    q_len = (quarter.dt.end_time.dt.normalize() - q_start).dt.days
    out["q_frac"] = (date - q_start).dt.days / q_len  # 0 at quarter start, 1 at quarter end
    out["day_of_week"] = date.dt.dayofweek.astype(float)
    return out
