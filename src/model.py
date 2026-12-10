"""Freight rate model.

Target is log(rate per mile). The prediction is built in three additive layers:

1. A structural linear model: distance curve, equipment, weight, geography,
   market index (ordinary movement and sudden jumps), a linear time trend and a within-quarter
   pricing ramp. This is the part that has to extrapolate into unseen months,
   which is why it is linear and not tree based.
2. Shrunk city and lane effects estimated on the residuals (cities or lanes
   the model has never seen simply get an effect of zero).
3. An optional gradient boosting model on what is left, for load-level
   non-linearities and interactions. It only sees load attributes, never the
   calendar or market level, so it cannot hurt extrapolation.

Mislabelled rates (about 1.4% of rows are off by 2x to 5x) are removed with
iterative residual trimming before each layer is fitted.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

from features import EQUIPMENT

# Load-level features only: the boosting layer never sees the calendar or the
# market level, so it cannot distort the forecast into unseen months.
GBM_FEATURES = [
    "log_distance", "weight", "weight_missing", "weight_capped", "equipment_code",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "circuity", "mi_dev",
]
GEO_COLUMNS = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]


def design_matrix(x: pd.DataFrame, weight_fill: float) -> pd.DataFrame:
    """Explicit, named columns for the structural linear layer."""
    d = pd.DataFrame(index=x.index)
    flatbed = (x["equipment"] == "Flatbed").astype(float)
    reefer = (x["equipment"] == "Reefer").astype(float)
    d["flatbed"], d["reefer"] = flatbed, reefer

    ld = x["log_distance"] - np.log(1000.0)
    d["ld"], d["ld2"], d["ld3"] = ld, ld**2, ld**3

    w = x["weight"].fillna(weight_fill) / 10_000.0
    d["w"], d["w2"] = w, w**2
    d["w_light"] = np.clip(1.5 - w, 0, None)  # extra premium below 15,000 lb
    d["w_capped"] = x["weight_capped"]
    d["w_missing"] = x["weight_missing"]

    for side in ("pickup", "delivery"):
        lat = (x[f"{side}_lat"] - 36.0) / 5.0
        lon = (x[f"{side}_lon"] + 91.0) / 13.0
        d[f"{side}_lat"], d[f"{side}_lon"] = lat, lon
        d[f"{side}_lat2"], d[f"{side}_lon2"], d[f"{side}_latlon"] = lat**2, lon**2, lat * lon
        d[f"{side}_lat3"], d[f"{side}_lon3"] = lat**3, lon**3
    d["lat_pair"] = d["pickup_lat"] * d["delivery_lat"]
    d["lon_pair"] = d["pickup_lon"] * d["delivery_lon"]

    d["log_mi_ex_jump"] = x["log_mi_ex_jump"]  # ordinary market movement
    d["mi_jump"] = x["mi_jump"]  # sudden regime jumps, priced more strongly

    d["trend"] = x["t_years"]
    q = x["q_frac"]
    for power in (1, 2, 3):  # within-quarter ramp, resets every quarter
        d[f"q{power}"] = q**power
        d[f"q{power}_flatbed"] = flatbed * q**power
        d[f"q{power}_reefer"] = reefer * q**power
    return d


class FreightRateModel:
    def __init__(self, use_gbm: bool = True, trim_sigma: float = 5.0,
                 city_shrink: float = 20.0, lane_shrink: float = 2.0, random_state: int = 0):
        self.use_gbm = use_gbm
        self.trim_sigma = trim_sigma
        self.city_shrink = city_shrink
        self.lane_shrink = lane_shrink
        self.random_state = random_state

    # ------------------------------------------------------------------ fit
    def fit(self, x: pd.DataFrame, rate: pd.Series) -> "FreightRateModel":
        y = np.log(rate.to_numpy(dtype=float) / x["distance"].to_numpy())
        self.weight_fill_ = float(x["weight"].median())
        # Coordinates outside the training range are clipped at prediction time, so
        # the polynomial geography terms never extrapolate for unseen cities.
        self.geo_lo_, self.geo_hi_ = x[GEO_COLUMNS].min(), x[GEO_COLUMNS].max()
        design = design_matrix(x, self.weight_fill_)

        # Layer 1: robust linear fit. Refit a few times, each time dropping rows
        # whose residual is more than trim_sigma robust standard deviations out.
        keep = np.ones(len(x), dtype=bool)
        for _ in range(4):
            self.linear_ = LinearRegression().fit(design[keep], y[keep])
            resid = y - self.linear_.predict(design)
            sigma = 1.4826 * np.median(np.abs(resid[keep] - np.median(resid[keep])))
            keep = np.abs(resid) < self.trim_sigma * sigma
        self.keep_ = keep
        self.sigma_ = float(sigma)

        # Layer 2: shrunk group means on the clean residuals.
        clean = x[keep]
        r = pd.Series(resid[keep], index=clean.index)
        self.pickup_fx_ = self._shrunk_mean(r, clean["pickup"], self.city_shrink)
        r = r - clean["pickup"].map(self.pickup_fx_)
        self.delivery_fx_ = self._shrunk_mean(r, clean["delivery"], self.city_shrink)
        r = r - clean["delivery"].map(self.delivery_fx_)
        self.lane_fx_ = self._shrunk_mean(r, clean["lane"], self.lane_shrink)
        r = r - clean["lane"].map(self.lane_fx_)

        # Layer 3: boosting on what is left.
        if self.use_gbm:
            self.gbm_ = HistGradientBoostingRegressor(
                max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=80,
                l2_regularization=1.0, categorical_features=[GBM_FEATURES.index("equipment_code")],
                random_state=self.random_state,
            ).fit(self._gbm_frame(clean), r)
        return self

    @staticmethod
    def _shrunk_mean(resid: pd.Series, groups: pd.Series, shrink: float) -> pd.Series:
        stats = resid.groupby(groups).agg(["sum", "count"])
        return stats["sum"] / (stats["count"] + shrink)

    @staticmethod
    def _gbm_frame(x: pd.DataFrame) -> pd.DataFrame:
        frame = x.assign(equipment_code=x["equipment"].map({name: i for i, name in enumerate(EQUIPMENT)}))
        return frame[GBM_FEATURES].astype(float)

    # -------------------------------------------------------------- predict
    def predict_log_rpm(self, x: pd.DataFrame) -> np.ndarray:
        x = x.copy()
        x[GEO_COLUMNS] = x[GEO_COLUMNS].clip(self.geo_lo_, self.geo_hi_, axis=1)
        pred = self.linear_.predict(design_matrix(x, self.weight_fill_))
        pred = pred + x["pickup"].map(self.pickup_fx_).fillna(0.0).to_numpy()
        pred = pred + x["delivery"].map(self.delivery_fx_).fillna(0.0).to_numpy()
        pred = pred + x["lane"].map(self.lane_fx_).fillna(0.0).to_numpy()
        if self.use_gbm:
            pred = pred + self.gbm_.predict(self._gbm_frame(x))
        return pred

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return np.exp(self.predict_log_rpm(x)) * x["distance"].to_numpy()

    def coefficients(self) -> pd.Series:
        return pd.Series(self.linear_.coef_, index=self.linear_.feature_names_in_)
