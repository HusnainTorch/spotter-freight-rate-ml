"""Rolling-origin backtest that mirrors the real task (predict the next two
unseen months), plus baselines, stress tests and a check that the reported
score is not flattered by hyper-parameter selection.

Run:  python src/validate.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

from features import EQUIPMENT, build_city_lookup, build_market_calendar, load_csv, make_features
from model import FreightRateModel

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"

# (train until, test from, test until): each test block is the two months after the cutoff.
FOLDS = [
    ("2025-04-30", "2025-05-01", "2025-06-30"),
    ("2025-06-30", "2025-07-01", "2025-08-31"),
    ("2025-08-31", "2025-09-01", "2025-10-31"),
]
# Settings compared in the selection check (section 4).
GRID = [{"lane_shrink": lane, "city_shrink": city, "use_gbm": gbm}
        for lane in (1.0, 2.0, 4.0, 8.0) for city in (5.0, 20.0, 50.0) for gbm in (True, False)]
RAW_FEATURES = ["distance", "weight", "equipment_code", "pickup_lat", "pickup_lon", "delivery_lat",
                "delivery_lon", "market_index", "day_of_year", "day_of_week"]


def metrics(actual: np.ndarray, pred: np.ndarray) -> dict:
    err = pred - actual
    ape = np.abs(err) / actual
    return {"MAE": np.mean(np.abs(err)), "RMSE": np.sqrt(np.mean(err**2)),
            "MAPE_%": 100 * np.mean(ape), "MedAPE_%": 100 * np.median(ape), "bias_%": 100 * np.median(err / actual)}


def raw_frame(df: pd.DataFrame, with_quote: bool) -> pd.DataFrame:
    """Untouched columns for the naive 'throw everything at a GBM' baselines."""
    frame = df.assign(equipment_code=df["equipment"].map({n: i for i, n in enumerate(EQUIPMENT)}),
                      day_of_year=df["date"].dt.dayofyear, day_of_week=df["date"].dt.dayofweek)
    return frame[RAW_FEATURES + (["quote_signal"] if with_quote else [])].astype(float)


def naive_gbm() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06, random_state=0)


def flag_label_anomalies(train: pd.DataFrame) -> np.ndarray:
    """Reference flag used only for reporting 'clean' metrics: rows whose rate is
    more than 5 robust sigmas from a full-data structural fit."""
    calendar = build_market_calendar(train)
    feats = make_features(train, calendar, build_city_lookup(train))
    model = FreightRateModel(use_gbm=False).fit(feats, train["posted_rate"])
    resid = np.log(train["posted_rate"] / train["distance"]) - model.predict_log_rpm(feats)
    return (np.abs(resid) > 5 * model.sigma_).to_numpy()


def window_predict(train: pd.DataFrame, cities: pd.DataFrame, cutoff: str, start: str, end: str,
                   hold_out_cities: set | None = None, **model_kwargs) -> tuple[np.ndarray, np.ndarray]:
    """Fit on rows up to `cutoff`, predict rows in [start, end]. Returns (row index, prediction).

    Labels of the test window are never read here. Its market_index is used,
    because that feature is also provided for the real validation set. With
    `hold_out_cities`, every load touching those cities is removed from training
    and only such loads are predicted (cold-start test)."""
    past = train[train["date"] <= cutoff]
    test = train[(train["date"] >= start) & (train["date"] <= end)]
    fit_rows = past
    if hold_out_cities:
        touches = train["pickup"].isin(hold_out_cities) | train["delivery"].isin(hold_out_cities)
        fit_rows, test = past[~touches.loc[past.index]], test[touches.loc[test.index]]
    calendar = build_market_calendar(past, test, fit_until=pd.Timestamp(cutoff))
    model = FreightRateModel(**model_kwargs).fit(make_features(fit_rows, calendar, cities), fit_rows["posted_rate"])
    return test.index.to_numpy(), model.predict(make_features(test, calendar, cities))


def main() -> None:
    OUT.mkdir(exist_ok=True)
    train = load_csv(ROOT / "data" / "train_test.csv")
    cities = build_city_lookup(train)
    anomaly = flag_label_anomalies(train)
    print(f"Label anomalies flagged: {anomaly.sum()} of {len(train)} ({100 * anomaly.mean():.2f}%)\n")
    rows = []

    def clean_mape(test_idx, pred) -> float:
        keep = ~anomaly[test_idx]
        return metrics(train.loc[test_idx, "posted_rate"].to_numpy()[keep], pred[keep])["MAPE_%"]

    def record(fold, name, test_idx, pred):
        actual = train.loc[test_idx, "posted_rate"].to_numpy()
        clean = ~anomaly[test_idx]
        rows.append({"fold": fold, "model": name, "rows": "all", **metrics(actual, pred)})
        rows.append({"fold": fold, "model": name, "rows": "clean", **metrics(actual[clean], pred[clean])})

    # ---- 1. the trap: random K-fold with every raw column looks better than it is ----
    y_log = np.log(train["posted_rate"])
    for with_quote in (True, False):
        oof = np.zeros(len(train))
        for tr_idx, te_idx in KFold(5, shuffle=True, random_state=0).split(train):
            gbm = naive_gbm().fit(raw_frame(train.iloc[tr_idx], with_quote), y_log.iloc[tr_idx])
            oof[te_idx] = np.exp(gbm.predict(raw_frame(train.iloc[te_idx], with_quote)))
        record("random 5-fold", f"naive GBM ({'with' if with_quote else 'no'} quote_signal)", np.arange(len(train)), oof)

    # ---- 2. rolling-origin backtest -----------------------------------------
    for cutoff, start, end in FOLDS:
        fold = f"train<= {cutoff[5:]} -> test {start[5:7]}-{end[5:7]}"
        tr = train[train["date"] <= cutoff]
        te = train[(train["date"] >= start) & (train["date"] <= end)]
        te_idx = te.index.to_numpy()

        record(fold, "baseline: median rate/mile x distance", te_idx,
               np.full(len(te), (tr["posted_rate"] / tr["distance"]).median()) * te["distance"].to_numpy())
        record(fold, "baseline: quote_signal x distance", te_idx, (te["quote_signal"] * te["distance"]).to_numpy())
        for with_quote in (True, False):
            gbm = naive_gbm().fit(raw_frame(tr, with_quote), np.log(tr["posted_rate"]))
            record(fold, f"naive GBM ({'with' if with_quote else 'no'} quote_signal)", te_idx,
                   np.exp(gbm.predict(raw_frame(te, with_quote))))
        for name, use_gbm in (("structural (linear + city/lane)", False), ("structural + residual GBM  [final]", True)):
            record(fold, name, *window_predict(train, cities, cutoff, start, end, use_gbm=use_gbm))

    # ---- 3. stress tests on the last fold ------------------------------------
    last = FOLDS[-1]
    # 3a. cities never seen in training: 8 random cities removed, repeated 8 times
    cold = []
    for seed in range(8):
        held = set(np.random.default_rng(seed).choice(sorted(cities.index), size=8, replace=False))
        idx, pred = window_predict(train, cities, *last, hold_out_cities=held)
        cold.append(clean_mape(idx, pred))
        if seed == 0:
            record("cold start: 8 unseen cities (09-10)", "structural + residual GBM  [final]", idx, pred)
    # 3b. the hardest version: remove the cities at the edges of the map
    edge = set()
    for column in ("lat", "lon"):
        edge |= set(cities[column].nsmallest(2).index) | set(cities[column].nlargest(2).index)
    idx, pred = window_predict(train, cities, *last, hold_out_cities=edge)
    record("cold start: edge-of-map cities (09-10)", "structural + residual GBM  [final]", idx, pred)
    # 3c. does the quarter-end ramp learned from Q1 and Q2 predict September?
    idx, pred = window_predict(train, cities, *last)
    month = train.loc[idx, "date"].dt.month.to_numpy()
    ramp_bias = {m: metrics(train.loc[idx[(month == m) & ~anomaly[idx]], "posted_rate"].to_numpy(),
                            pred[(month == m) & ~anomaly[idx]])["bias_%"] for m in (9, 10)}

    # ---- 4. selection check ---------------------------------------------------
    # Pick the settings using folds 1 and 2 only, then score them on fold 3, which
    # played no part in the choice.
    grid_rows = []
    for params in GRID:
        scores = [clean_mape(*window_predict(train, cities, *fold, **params)) for fold in FOLDS]
        grid_rows.append({**params, "fold1": scores[0], "fold2": scores[1], "fold3_untouched": scores[2],
                          "select_score": float(np.mean(scores[:2]))})
    grid = pd.DataFrame(grid_rows).sort_values("select_score").reset_index(drop=True)
    grid.to_csv(OUT / "selection_check.csv", index=False)

    # ---- output ---------------------------------------------------------------
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "backtest_metrics.csv", index=False)
    pd.set_option("display.width", 200, "display.max_rows", 200, "display.float_format", "{:.2f}".format)
    for subset in ("clean", "all"):
        print(f"=== metrics on {subset} rows ===")
        print(table[table["rows"] == subset].drop(columns="rows").to_string(index=False), "\n")

    summary = (table[table["fold"].str.startswith("train<=")].groupby(["model", "rows"], sort=False)
               [["MAE", "RMSE", "MAPE_%", "MedAPE_%"]].mean().reset_index())
    summary.to_csv(OUT / "backtest_summary.csv", index=False)
    print("=== mean over the three time folds ===")
    print(summary.to_string(index=False))

    print("\n=== stress tests (final model, clean rows, Sep-Oct) ===")
    print(f"8 random unseen cities, 8 draws: MAPE mean {np.mean(cold):.2f}%, worst {np.max(cold):.2f}%")
    print(f"quarter-end ramp check, trained to Aug: median error Sep {ramp_bias[9]:+.2f}%, Oct {ramp_bias[10]:+.2f}%")

    print("\n=== selection check: settings chosen on folds 1-2, scored on untouched fold 3 ===")
    print(grid.head(5).to_string(index=False))
    best = grid.iloc[0]
    print(f"\nChosen on folds 1-2: lane_shrink={best['lane_shrink']:g}, city_shrink={best['city_shrink']:g}, "
          f"use_gbm={bool(best['use_gbm'])}. MAPE on untouched fold 3: {best['fold3_untouched']:.2f}%")


if __name__ == "__main__":
    main()
