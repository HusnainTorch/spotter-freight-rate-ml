"""Train on all labelled data and write the two submission files.

Run:  python src/train_predict.py
Then: python score.py --predictions outputs/validation_predictions.csv \\
          --december-predictions outputs/december_chart_inputs.csv --output-dir outputs/scorer_results
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from features import build_city_lookup, build_market_calendar, load_csv, make_features
from model import FreightRateModel

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data", ROOT / "outputs"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    train = load_csv(DATA / "train_test.csv")
    validation = load_csv(DATA / "validation.csv")
    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    december = pd.read_csv(DATA / "december_chart_inputs.csv")

    # Shared context. The calendar uses the market_index *feature* of both files
    # (never a label); weekday factors are fitted on the training period only.
    cities = build_city_lookup(train, validation)
    calendar = build_market_calendar(train, validation, fit_until=train["date"].max())

    model = FreightRateModel().fit(make_features(train, calendar, cities), train["posted_rate"])
    print(f"Trained on {len(train):,} loads; {int((~model.keep_).sum())} label anomalies trimmed "
          f"({100 * (~model.keep_).mean():.2f}%), residual sigma {model.sigma_:.4f} (log scale).")

    # ---- 12,000 validation loads -------------------------------------------
    predicted = pd.Series(model.predict(make_features(validation, calendar, cities)), index=validation["load_id"])
    result = template[["load_id"]].copy()
    result["predicted_rate"] = result["load_id"].map(predicted).round(2)
    assert result["predicted_rate"].notna().all() and (result["predicted_rate"] > 0).all()
    result.to_csv(OUT / "validation_predictions.csv", index=False)
    print(f"Wrote {len(result):,} predictions -> {OUT / 'validation_predictions.csv'}")

    # ---- fixed December lane --------------------------------------------------
    # The chart rows carry no market_index or coordinates. Coordinates come from the
    # city lookup; the market level for each date is that day's median market_index
    # in validation.csv, and the load-specific deviation is set to zero.
    dec_features = make_features(december.assign(date=pd.to_datetime(december["date"])), calendar, cities)
    december["predicted_rate"] = np.round(model.predict(dec_features), 2)
    december.to_csv(OUT / "december_chart_inputs.csv", index=False)
    print(f"Wrote 31 December predictions -> {OUT / 'december_chart_inputs.csv'}")

    # ---- how sure is the December line? ----------------------------------------
    # (a) Typical per-load error: 5th and 95th percentile of actual/predicted on a
    #     forward holdout (train to August, predict September and October).
    # (b) The one big assumption: the quarter-end ramp repeats in December. The
    #     "no ramp" scenario freezes the ramp at its 30 November level.
    past, future = train[train["date"] <= "2025-08-31"], train[train["date"] > "2025-08-31"]
    holdout_calendar = build_market_calendar(past, future, fit_until=pd.Timestamp("2025-08-31"))
    holdout_model = FreightRateModel().fit(make_features(past, holdout_calendar, cities), past["posted_rate"])
    ratio = future["posted_rate"].to_numpy() / holdout_model.predict(make_features(future, holdout_calendar, cities))
    low, high = np.quantile(ratio, [0.05, 0.95])
    no_ramp = dec_features.assign(q_frac=dec_features["q_frac"].clip(upper=60 / 91))  # 30 Nov is day 60 of 91

    ranges = pd.DataFrame({
        "date": december["date"],
        "predicted_rate": december["predicted_rate"],
        "low_90": np.round(december["predicted_rate"] * low, 2),
        "high_90": np.round(december["predicted_rate"] * high, 2),
        "no_ramp_scenario": np.round(model.predict(no_ramp), 2),
    })
    ranges.to_csv(OUT / "december_range.csv", index=False)
    print(f"90% of held-out loads fell between {100 * (low - 1):+.1f}% and {100 * (high - 1):+.1f}% of the prediction.")
    gap = 100 * (ranges["predicted_rate"].iloc[-1] / ranges["no_ramp_scenario"].iloc[-1] - 1)
    print(f"If the quarter-end ramp does not repeat, the 31 December prediction is {gap:.1f}% too high.")

    (OUT / "figures").mkdir(exist_ok=True)
    days = pd.to_datetime(ranges["date"])
    fig, ax = plt.subplots(figsize=(10, 4), dpi=160)
    ax.fill_between(days, ranges["low_90"], ranges["high_90"], color="#257de0", alpha=0.15, linewidth=0,
                    label="90% range for a single load")
    ax.plot(days, ranges["predicted_rate"], color="#257de0", linewidth=2, label="prediction (submitted)")
    ax.plot(days, ranges["no_ramp_scenario"], color="#f47230", linewidth=1.6, linestyle="--",
            label="scenario: no quarter-end ramp")
    ax.set_ylabel("Rate ($)")
    ax.set_title("December 2025, Lexington to Fort Wayne: prediction, range and ramp sensitivity",
                 loc="left", fontsize=11, fontweight="bold")
    ax.grid(axis="y", color="#e6e6e6")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "december_range.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
