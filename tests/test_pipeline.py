"""Guards against the failure modes that matter for this task: label leakage,
reliance on quote_signal, breakage on unseen cities, and malformed outputs.

Run:  pytest -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from features import build_city_lookup, build_market_calendar, load_csv, make_features  # noqa: E402
from model import FreightRateModel  # noqa: E402
from validate import window_predict  # noqa: E402

CUTOFF, START, END = "2025-06-30", "2025-07-01", "2025-08-31"


@pytest.fixture(scope="module")
def train() -> pd.DataFrame:
    # every 4th row keeps the suite fast while covering all dates and cities
    return load_csv(ROOT / "data" / "train_test.csv").iloc[::4].reset_index(drop=True)


@pytest.fixture(scope="module")
def cities(train) -> pd.DataFrame:
    return build_city_lookup(train)


def test_features_never_read_label_or_quote_signal(train, cities):
    calendar = build_market_calendar(train)
    with_cols = make_features(train, calendar, cities)
    without = make_features(train.drop(columns=["posted_rate", "quote_signal"]), calendar, cities)
    pd.testing.assert_frame_equal(with_cols, without)


def test_future_labels_cannot_change_a_backtest_prediction(train, cities):
    _, baseline = window_predict(train, cities, CUTOFF, START, END, use_gbm=False)
    tampered = train.copy()
    future = tampered["date"] > CUTOFF
    tampered.loc[future, "posted_rate"] = tampered.loc[future, "posted_rate"] * 3.0
    tampered.loc[future, "quote_signal"] = 99.0
    _, after = window_predict(tampered, cities, CUTOFF, START, END, use_gbm=False)
    np.testing.assert_allclose(baseline, after)


def test_weekday_factors_use_only_the_past(train):
    cutoff = pd.Timestamp(CUTOFF)
    base = build_market_calendar(train, fit_until=cutoff)
    tampered = train.copy()
    tampered.loc[tampered["date"] > cutoff, "market_index"] *= 1.5
    changed = build_market_calendar(tampered, fit_until=cutoff)
    past = base.index <= cutoff
    np.testing.assert_allclose(base.loc[past, "week_fac"], changed.loc[past, "week_fac"])
    np.testing.assert_allclose(base["week_fac"].groupby(base.index.dayofweek).first(),
                               changed["week_fac"].groupby(changed.index.dayofweek).first())


def test_market_jumps_are_detected(train):
    calendar = build_market_calendar(train)
    jump_days = calendar.index[calendar["mi_jump"].diff().abs() > 0]
    assert [d.strftime("%m-%d") for d in jump_days] == ["04-16", "07-25", "10-03"]


def test_unseen_city_and_out_of_range_coordinates_get_a_sane_price(train, cities):
    calendar = build_market_calendar(train)
    model = FreightRateModel(use_gbm=False).fit(make_features(train, calendar, cities), train["posted_rate"])
    row = train.iloc[[0]].assign(pickup="Nowhere", delivery="Elsewhere")
    lookup = pd.concat([cities, pd.DataFrame({"lat": [10.0, 60.0], "lon": [-140.0, -50.0]}, index=["Nowhere", "Elsewhere"])])
    price = model.predict(make_features(row, calendar, lookup))[0]
    per_mile = price / row["distance"].iloc[0]
    assert np.isfinite(price) and 1.0 < per_mile < 5.0


def test_december_chart_rows_build_complete_features(train):
    validation = load_csv(ROOT / "data" / "validation.csv")
    december = pd.read_csv(ROOT / "data" / "december_chart_inputs.csv")
    calendar = build_market_calendar(train, validation, fit_until=train["date"].max())
    feats = make_features(december, calendar, build_city_lookup(train, validation))
    numeric = feats.drop(columns=["pickup", "delivery", "lane", "equipment"])
    assert len(feats) == 31 and not numeric.isna().any().any()


def test_dirty_weights_are_handled(train, cities):
    calendar = build_market_calendar(train)
    feats = make_features(train, calendar, cities)
    assert (feats["weight"].dropna() >= 0).all()
    assert feats["weight_missing"].sum() == train["weight"].isna().sum()


def test_submission_files_are_valid():
    path = ROOT / "outputs" / "validation_predictions.csv"
    if not path.exists():
        pytest.skip("run src/train_predict.py first")
    predictions = pd.read_csv(path)
    template = pd.read_csv(ROOT / "data" / "validation_predictions_template.csv")
    assert list(predictions.columns) == ["load_id", "predicted_rate"]
    assert predictions["load_id"].tolist() == template["load_id"].tolist()
    assert predictions["predicted_rate"].between(50, 20_000).all()
    december = pd.read_csv(ROOT / "outputs" / "december_chart_inputs.csv")
    assert len(december) == 31 and (december["predicted_rate"] > 0).all()
