# Freight rate prediction (Spotter ML Engineer assessment)

Predicts the posted rate of a truckload from its lane, distance, equipment, weight, date and market index.
Trained on `data/train_test.csv` (Jan to Oct 2025), it predicts the 12,000 loads in `data/validation.csv` (Nov to Dec 2025).

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/validate.py        # forward-in-time backtest, stress tests, selection check (about 1 min)
python src/eda.py             # key findings + figures in outputs/figures
python src/train_predict.py   # trains on all data, writes both submission files + December range

python score.py --predictions outputs/validation_predictions.csv \
  --december-predictions outputs/december_chart_inputs.csv \
  --output-dir outputs/scorer_results

pytest -q                     # leakage and robustness tests
```

Everything is deterministic (fixed seeds), needs no GPU and finishes in about two minutes.

## What is in here

| Path | Purpose |
|---|---|
| `src/features.py` | Cleaning and feature engineering, including the market calendar |
| `src/model.py` | The model: structural linear layer, city/lane effects, residual boosting |
| `src/validate.py` | Rolling-origin backtest, baselines, unseen-city stress tests, selection check |
| `src/train_predict.py` | Final fit and the two output files |
| `src/eda.py` | Exploration and report figures |
| `tests/test_pipeline.py` | Tests for label leakage, quote_signal independence, unseen cities, output format |
| `outputs/validation_predictions.csv` | Final answer: `load_id,predicted_rate` for all 12,000 loads |
| `outputs/december_chart_inputs.csv` | The fixed December lane with `predicted_rate` filled in |
| `outputs/scorer_results/candidate_december.png` | Chart produced by the provided `score.py` |
| `outputs/december_range.csv` | December prediction with a 90% range and a "no ramp" scenario |
| `outputs/backtest_metrics.csv`, `outputs/selection_check.csv` | Every backtest number quoted in the report |
| `report/Freight_Rate_Report.docx` | Written report |

## Key findings

1. **The task is a forecast.** Training covers Jan to Oct, validation is Nov to Dec. A random split overstates accuracy, so validation is forward in time with a two-month horizon.
2. **`quote_signal` cannot be trusted.** It equals the true rate per mile in Jan, Feb, Mar, Jun and Sep, is inverted in Apr, May, Jul and Oct, and is pure noise in Aug. A label-free check (its correlation with distance) shows Nov and Dec look like August, so the model does not use it.
3. **About 1.4% of training rates are wrong by a factor of 2 to 6**, in both directions. They are trimmed during fitting with robust residual thresholds.
4. **Other data issues:** negative weights (sign flips), missing weights, weights capped at 47,500 lb, missing market index, and 8 cities plus 12% of lanes in validation that never appear in training.
5. **Prices follow a clear calendar structure:** a steady upward trend, a ramp towards each quarter end that resets on the first day of the next quarter, a weekday cycle that follows `market_index`, and sudden market regime jumps.

## Model

The target is log(rate per mile). The prediction is the sum of three layers:

1. **Structural linear model** with a distance curve, equipment, weight, geography (lat/lon, so unseen cities work), the market index (ordinary movement and sudden jumps priced separately), a linear trend and a within-quarter ramp that differs by equipment. This layer does the extrapolation into unseen months, which tree models cannot do.
2. **Shrunk city and lane effects** on the residuals. Unseen cities and lanes get zero.
3. **Gradient boosting on the remaining residual** using load attributes only. It never sees the calendar, so it cannot distort the forecast.

## Backtest (mean of three forward folds, rows with clean labels)

| Model | MAE ($) | RMSE ($) | MAPE |
|---|---|---|---|
| Median rate per mile x distance | 197.56 | 276.88 | 9.37% |
| quote_signal x distance | 234.79 | 370.47 | 11.92% |
| Naive GBM on raw columns | 85.27 | 124.81 | 3.60% |
| Structural linear + city/lane | 31.42 | 45.40 | 1.33% |
| **Final: structural + residual GBM** | **30.36** | **43.90** | **1.28%** |

On all rows, including the mislabelled ones that no model can predict, the final model scores MAE 84.49 and MAPE 3.65%.

Checks on that number:

- **Selection check.** Shrinkage settings and the boosting layer were chosen on folds 1 and 2 only. On fold 3, which played no part in the choice, MAPE is 1.20%.
- **Noise floor.** Out-of-sample residual spread is about 1.5% per load, which puts the best achievable MAPE near 1.2%. The model is at that floor, so the remaining error is noise, not missing signal.
- **Unseen cities.** With 8 random cities removed from training (8 repeats), MAPE on their loads is 1.48% (worst draw 1.52%). With the cities at the edges of the map removed, 1.62%.
- **Ramp check.** Trained to August, the model predicts September, a quarter-end ramp month, with a median error of -0.18%.

## Assumptions and limits

- **December ramp.** The forecast assumes the quarter-end ramp seen in March, June and September repeats in December. No December data exists to confirm it. If it does not repeat, predictions for 31 December are too high by 2.5% (Dry Van), 5.1% (Reefer) and 8.2% (Flatbed), and by 1.7% on average over December. November is barely affected. `outputs/december_range.csv` and `outputs/figures/december_range.png` show this scenario.
- **December market index.** The chart rows have no `market_index`. Each date uses the median `market_index` of that date's loads in `validation.csv`.
- **Metric.** The evaluation metric is not disclosed. Predictions target the typical (median) rate, which suits MAE and MAPE. If the hidden labels contain the same 2x to 6x anomalies, RMSE will be dominated by them for any model.
- **Market jumps.** The jump effect is estimated from three events only.
