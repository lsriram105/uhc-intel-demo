"""ASSESS: how big is the TB need, and how much of it are we missing?

A gradient-boosted model (Poisson loss) learns TB yield from active case-finding
screening events (portable CXR + AI), then estimates expected incidence in every
LGU. Expected minus notified = estimated missing cases. Quantile models give an
80% range so nobody mistakes an estimate for a count.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold

FEATURES = ["poverty_pct", "log_density", "malnutrition_pct", "smoking_pct", "crowding_idx", "travel_min_hospital", "urban_pct"]
LABELS = {"poverty_pct": "Poverty incidence", "log_density": "Population density", "malnutrition_pct": "Malnutrition",
          "smoking_pct": "Smoking prevalence", "crowding_idx": "Household crowding",
          "travel_min_hospital": "Travel time to hospital", "urban_pct": "Urbanisation"}


@dataclass
class TBModel:
    median: HistGradientBoostingRegressor
    lo: HistGradientBoostingRegressor
    hi: HistGradientBoostingRegressor
    cv_mae: float
    cv_baseline_mae: float
    importance: pd.DataFrame


def _hgb(**kw):
    return HistGradientBoostingRegressor(max_iter=250, learning_rate=0.05, max_leaf_nodes=15,
                                         min_samples_leaf=20, l2_regularization=1.0, random_state=11, **kw)


def fit(screening: pd.DataFrame) -> TBModel:
    X = screening[FEATURES].to_numpy()
    y = (screening.confirmed_tb / screening.screened * 1e5).to_numpy()
    w = screening.screened.to_numpy()
    maes, base = [], []
    for tr, te in KFold(5, shuffle=True, random_state=3).split(X):
        m = _hgb(loss="poisson").fit(X[tr], y[tr], sample_weight=w[tr])
        maes.append(np.average(np.abs(m.predict(X[te]) - y[te]), weights=w[te]))
        base.append(np.average(np.abs(np.average(y[tr], weights=w[tr]) - y[te]), weights=w[te]))
    median = _hgb(loss="poisson").fit(X, y, sample_weight=w)
    lo = _hgb(loss="quantile", quantile=0.1).fit(X, y, sample_weight=w)
    hi = _hgb(loss="quantile", quantile=0.9).fit(X, y, sample_weight=w)
    pi = permutation_importance(median, X, y, sample_weight=w, n_repeats=8, random_state=5,
                                scoring="neg_mean_absolute_error")
    imp = (pd.DataFrame({"feature": [LABELS[f] for f in FEATURES], "importance": pi.importances_mean})
           .sort_values("importance", ascending=True))
    imp["importance"] = imp.importance / imp.importance.sum()
    return TBModel(median, lo, hi, float(np.mean(maes)), float(np.mean(base)), imp)


def estimate(model: TBModel, lgus: pd.DataFrame, notifications: pd.DataFrame, year: int = 2025) -> pd.DataFrame:
    L = lgus.assign(log_density=np.log(lgus.density))
    X = L[FEATURES].to_numpy()
    rate = model.median.predict(X)
    lo, hi = model.lo.predict(X), model.hi.predict(X)
    lo, hi = np.minimum(lo, rate), np.maximum(hi, rate)
    n = notifications[notifications.year == year].set_index("lgu_psgc").notified_cases
    out = L[["psgc", "lgu", "province", "population", "gida", "poverty_pct", "travel_min_hospital"]].copy()
    out["expected_rate"] = rate.round(0)
    out["expected_cases"] = (rate * L.population / 1e5).round(0)
    out["expected_lo"] = (lo * L.population / 1e5).round(0)
    out["expected_hi"] = (hi * L.population / 1e5).round(0)
    out["notified_cases"] = out.psgc.map(n).fillna(0).astype(int)
    out["missing_cases"] = (out.expected_cases - out.notified_cases).clip(lower=0)
    out["missing_per_100k"] = (out.missing_cases / out.population * 1e5).round(0)
    out["detection_pct"] = (out.notified_cases / out.expected_cases * 100).clip(upper=100).round(0)
    return out
