"""Exploration that drives the modelling decisions. Prints the key numbers and
saves the report figures to outputs/figures.

Run:  python src/eda.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from features import build_city_lookup, build_market_calendar, load_csv, make_features
from model import FreightRateModel, design_matrix

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "outputs" / "figures"
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
TIME_TERMS = ["mi_jump", "log_mi_ex_jump", "trend"] + [f"q{p}{s}" for p in (1, 2, 3) for s in ("", "_flatbed", "_reefer")]

plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": MUTED, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True, "figure.dpi": 160})


def title(ax, text):
    ax.set_title(text, loc="left", fontsize=11, fontweight="bold")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    train = load_csv(ROOT / "data" / "train_test.csv")
    valid = load_csv(ROOT / "data" / "validation.csv")
    train["rpm"] = train["posted_rate"] / train["distance"]
    both = pd.concat([train.assign(split="train"), valid.assign(split="validation")])
    both["month"] = both["date"].dt.to_period("M").astype(str)

    # ---------------------------------------------------------------- overview
    print("== shape and dates")
    for name, df in (("train_test", train), ("validation", valid)):
        print(f"{name}: {len(df):,} rows, {df['date'].min().date()} to {df['date'].max().date()}")
    print("\n== data quality (train / validation)")
    for label, fn in (("missing weight", lambda d: d["weight"].isna().sum()),
                      ("negative weight", lambda d: (d["weight"] < 0).sum()),
                      ("weight at 47,500 cap", lambda d: (d["weight"].abs() == 47_500).sum()),
                      ("missing market_index", lambda d: d["market_index"].isna().sum()),
                      ("distance at 70 mi floor", lambda d: (d["distance"] == 70).sum())):
        print(f"{label:26s} {fn(train):6d} / {fn(valid):5d}")
    cities_train = set(train["pickup"]) | set(train["delivery"])
    new_city = ~(valid["pickup"].isin(cities_train) & valid["delivery"].isin(cities_train))
    lanes_train = set(train["pickup"] + ">" + train["delivery"])
    print(f"validation rows touching a city never seen in training: {new_city.sum()} ({100 * new_city.mean():.1f}%)")
    print(f"validation rows on a lane never seen in training: {100 * (~(valid['pickup'] + '>' + valid['delivery']).isin(lanes_train)).mean():.1f}%")

    # ------------------------------------------------- quote_signal by month
    truth = train.groupby(train["date"].dt.to_period("M").astype(str)).apply(
        lambda d: pd.Series({"spearman_vs_true_rate_per_mile": d["quote_signal"].corr(d["rpm"], method="spearman"),
                             "share_within_3pct": ((d["quote_signal"] / d["rpm"] - 1).abs() < 0.03).mean()}))
    proxy = both.groupby("month").apply(lambda d: d["quote_signal"].corr(np.log(d["distance"])))
    print("\n== quote_signal vs the true rate per mile, by month (train only)")
    print(truth.round(3).to_string())
    print("\n== label-free check: corr(quote_signal, log distance) by month, train + validation")
    print(proxy.round(3).to_string())

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    months = list(proxy.index)
    axes[0].bar(truth.index.str[5:], truth["spearman_vs_true_rate_per_mile"], color=BLUE, width=0.6)
    axes[0].axhline(0, color="#999999", lw=0.8)
    axes[0].set_ylim(-1.1, 1.1)
    axes[0].set_xlabel("2025 month (training data)")
    title(axes[0], "quote_signal vs actual rate per mile (rank correlation)")
    colors = [BLUE if m <= "2025-10" else ORANGE for m in months]
    axes[1].bar([m[5:] for m in months], proxy.values, color=colors, width=0.6)
    axes[1].axhline(0, color="#999999", lw=0.8)
    axes[1].set_ylim(-1.1, 1.1)
    axes[1].set_xlabel("2025 month (01-10 training, 11-12 validation)")
    axes[1].annotate("Nov and Dec: zero,\nsame as August", xy=(10.5, 0.02), xytext=(9.4, -0.55), fontsize=9, color=INK,
                     ha="center", arrowprops={"arrowstyle": "-", "color": "#999999"})
    title(axes[1], "quote_signal vs log distance (needs no label)")
    fig.tight_layout()
    fig.savefig(FIG / "quote_signal_regimes.png")
    plt.close(fig)

    # ------------------------------------------- price level through the year
    cities = build_city_lookup(train, valid)
    calendar = build_market_calendar(train, valid, fit_until=train["date"].max())
    feats = make_features(train, calendar, cities)
    model = FreightRateModel(use_gbm=False).fit(feats, train["posted_rate"])
    coef = model.coefficients()
    resid = np.log(train["rpm"]) - model.predict_log_rpm(feats)
    design = design_matrix(feats, model.weight_fill_)
    time_part = design[TIME_TERMS] @ coef[TIME_TERMS]
    level_actual = (time_part + resid)[model.keep_].groupby(train["date"][model.keep_]).mean()

    # the model's calendar part, averaged over each day's loads, for the whole year
    feats_valid = make_features(valid, calendar, cities)
    time_valid = design_matrix(feats_valid, model.weight_fill_)[TIME_TERMS] @ coef[TIME_TERMS]
    level_model = pd.concat([time_part.groupby(train["date"]).mean(), time_valid.groupby(valid["date"]).mean()])
    base = level_model.iloc[:31].mean()

    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
    axes[0].plot(level_model.index, 100 * (np.exp(level_model - base) - 1), color=ORANGE, lw=1.6, label="model (fit Jan-Oct, forecast Nov-Dec)")
    dry = level_actual  # day averages over the equipment mix, close to the Dry Van curve
    axes[0].plot(dry.index, 100 * (np.exp(dry - base) - 1), color=BLUE, lw=0, marker="o", ms=2.2, label="actual daily level, load mix removed")
    axes[0].axvspan(pd.Timestamp("2025-11-01"), pd.Timestamp("2025-12-31"), color="#f4f4f4", zorder=0)
    axes[0].set_ylabel("price level vs January (%)")
    axes[0].legend(frameon=False, loc="upper left", fontsize=9)
    title(axes[0], "Price level through 2025: trend, quarter-end ramp with reset, market jumps, weekday cycle")
    axes[1].plot(calendar.index, calendar["mi_day"], color=MUTED, lw=1.0, label="daily median market_index")
    axes[1].plot(calendar.index, calendar["mi_level"], color=BLUE, lw=1.8, label="de-seasonalised level")
    axes[1].axvspan(pd.Timestamp("2025-11-01"), pd.Timestamp("2025-12-31"), color="#f4f4f4", zorder=0)
    axes[1].set_ylabel("market_index")
    axes[1].legend(frameon=False, loc="upper right", fontsize=9)
    title(axes[1], "market_index: weekday cycle plus three sudden jumps (shaded = validation period)")
    fig.tight_layout()
    fig.savefig(FIG / "price_level.png")
    plt.close(fig)
    print("\n== structural model, calendar and market coefficients (log scale)")
    print(coef[["log_mi_ex_jump", "mi_jump", "trend", "flatbed", "reefer"]].round(4).to_string())
    print(f"clean residual sigma: {model.sigma_:.4f}")

    # --------------------------------------------------------- label anomalies
    ratio = np.exp(resid)
    bad = ~model.keep_
    print(f"\n== label anomalies: {bad.sum()} rows ({100 * bad.mean():.2f}%), "
          f"{(ratio[bad] > 1).sum()} too high (median x{np.median(ratio[bad & (ratio > 1)]):.1f}), "
          f"{(ratio[bad] < 1).sum()} too low (median x{np.median(ratio[bad & (ratio < 1)]):.2f})")
    fig, ax = plt.subplots(figsize=(8, 3.4))
    bins = np.logspace(np.log10(0.12), np.log10(8), 90)
    ax.hist(ratio[~bad], bins=bins, color=BLUE, label="normal loads")
    ax.hist(ratio[bad], bins=bins, color=ORANGE, label="flagged as label anomalies")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([0.2, 0.5, 1, 2, 5], ["0.2x", "0.5x", "1x", "2x", "5x"])
    ax.set_xlabel("actual rate / rate expected by the structural model")
    ax.set_ylabel("loads (log scale)")
    ax.legend(frameon=False, fontsize=9)
    title(ax, "About 1.4% of rates are off by a factor of 2 to 6 in either direction")
    fig.tight_layout()
    fig.savefig(FIG / "label_anomalies.png")
    plt.close(fig)

    # ---------------------------------------------------------- backtest chart
    summary_path = ROOT / "outputs" / "backtest_metrics.csv"
    if summary_path.exists():
        m = pd.read_csv(summary_path)
        m = m[(m["rows"] == "clean") & m["fold"].str.startswith("train<=")]
        order = ["baseline: median rate/mile x distance", "baseline: quote_signal x distance",
                 "naive GBM (with quote_signal)", "naive GBM (no quote_signal)",
                 "structural (linear + city/lane)", "structural + residual GBM  [final]"]
        mean = m.groupby("model")["MAPE_%"].mean().reindex(order)
        fig, ax = plt.subplots(figsize=(8, 3.2))
        bars = ax.barh([o.replace("  [final]", " (final)") for o in order][::-1], mean.values[::-1],
                       color=[BLUE if "final" in o else "#9dc8f7" for o in order][::-1], height=0.6)
        for bar, value in zip(bars, mean.values[::-1]):
            ax.text(value + 0.15, bar.get_y() + bar.get_height() / 2, f"{value:.2f}%", va="center", fontsize=9)
        ax.set_xlabel("MAPE on clean rows, mean of three forward-in-time folds")
        ax.grid(axis="y", visible=False)
        title(ax, "Backtest: predicting the next two unseen months")
        fig.tight_layout()
        fig.savefig(FIG / "backtest.png")
        plt.close(fig)
    print(f"\nFigures saved to {FIG}")


if __name__ == "__main__":
    main()
