"""ANTICIPATE: dengue early warning, four weeks ahead, per LGU.

* Endemic channel (classic surveillance method): for each epi week, the median,
  75th percentile and mean + 2 SD of the previous years (2020-2025, the 2019
  national epidemic year excluded) define Expected / Alert / Epidemic zones.
* Forecast: direct multi-horizon gradient boosting (one Poisson model per horizon)
  on recent cases, lagged rainfall and seasonality. The 80% range comes from a
  negative-binomial predictive distribution around that forecast, with the
  overdispersion estimated per horizon from training residuals.
* Backtest: models trained to mid-2025 are scored on the following 12 months
  against a seasonal-naive baseline, so the audience sees how good it is.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import nbinom
from sklearn.ensemble import HistGradientBoostingRegressor

HORIZONS = (1, 2, 3, 4)
CHANNEL_YEARS = range(2020, 2026)


def features(dw: pd.DataFrame, lgus: pd.DataFrame) -> pd.DataFrame:
    d = dw.sort_values(["lgu_psgc", "week_start"]).copy()
    pop = d.lgu_psgc.map(lgus.set_index("psgc").population)
    d["rate"] = d.cases / pop * 1e5
    d["lrate"] = np.log1p(d.rate)
    g = d.groupby("lgu_psgc", sort=False)
    for k in range(4):
        d[f"lag{k}"] = g.lrate.shift(k)
    d["roll4"] = g.lrate.transform(lambda s: s.rolling(4).mean())
    d["roll12"] = g.lrate.transform(lambda s: s.rolling(12).mean())
    d["trend"] = d.roll4 - g.lrate.shift(4).transform(lambda s: s.rolling(4).mean())
    d["rain_2_5"] = g.rainfall_mm.transform(lambda s: s.shift(2).rolling(4).sum())
    d["rain_6_9"] = g.rainfall_mm.transform(lambda s: s.shift(6).rolling(4).sum())
    # how far above 'normal for this week' the LGU is running (helps the model hold onto surges)
    hist = d[d.iso_year.isin(CHANNEL_YEARS)]
    base = hist.groupby(["lgu_psgc", "iso_week"]).lrate.mean().rename("base_now")
    d = d.join(base, on=["lgu_psgc", "iso_week"])
    d["base_now"] = d.base_now.fillna(d.groupby("lgu_psgc").lrate.transform("mean"))
    g = d.groupby("lgu_psgc", sort=False)
    d["anom0"] = d.lag0 - d.base_now
    d["anom4"] = d.roll4 - g.base_now.transform(lambda s: s.rolling(4).mean())
    d["woy_sin"] = np.sin(2 * np.pi * d.iso_week / 52.18)
    d["woy_cos"] = np.cos(2 * np.pi * d.iso_week / 52.18)
    attrs = lgus.set_index("psgc")
    d["log_density"] = np.log(d.lgu_psgc.map(attrs.density))
    d["urban_pct"] = d.lgu_psgc.map(attrs.urban_pct)
    for h in HORIZONS:
        d[f"y{h}"] = g.lrate.shift(-h)
    d["pop"] = pop
    return d


FEATS = ["lag0", "lag1", "lag2", "lag3", "roll4", "roll12", "trend", "base_now", "anom0", "anom4",
         "rain_2_5", "rain_6_9", "woy_sin", "woy_cos", "log_density", "urban_pct"]


def _central():
    return HistGradientBoostingRegressor(loss="poisson", max_iter=200, learning_rate=0.06,
                                         max_leaf_nodes=20, min_samples_leaf=40, random_state=21)


def _dispersion(mu, y):
    """Method-of-moments NB dispersion k: Var = mu + mu^2 / k."""
    excess = np.sum((y - mu) ** 2 - mu)
    return float(np.clip(np.sum(mu ** 2) / excess, 0.5, 50)) if excess > 0 else 50.0


def nb_interval(mu, k, lo=0.1, hi=0.9):
    mu = np.maximum(np.asarray(mu, float), 1e-6)
    p = k / (k + mu)
    return nbinom.ppf(lo, k, p), nbinom.ppf(hi, k, p)


@dataclass
class DengueModel:
    models: dict = field(default_factory=dict)      # h -> Poisson GBM on weekly rate per 100k
    dispersion: dict = field(default_factory=dict)  # h -> NB k
    backtest: dict = field(default_factory=dict)


def _fit_h(tr, h):
    m = _central().fit(tr[FEATS], np.expm1(tr[f"y{h}"]))
    mu = m.predict(tr[FEATS]) * tr["pop"] / 1e5
    y = np.expm1(tr[f"y{h}"]) * tr["pop"] / 1e5
    return m, _dispersion(mu.to_numpy(), y.round().to_numpy())


def fit(feat: pd.DataFrame, backtest: bool = True) -> DengueModel:
    dm = DengueModel()
    base = feat.dropna(subset=FEATS)
    for h in HORIZONS:
        dm.models[h], dm.dispersion[h] = _fit_h(base.dropna(subset=[f"y{h}"]), h)
    if backtest:
        cut, end = pd.Timestamp("2025-06-30"), pd.Timestamp("2026-06-29")
        for h in HORIZONS:
            tr = base[(base.week_start <= cut - pd.Timedelta(weeks=h))].dropna(subset=[f"y{h}"])
            te = base[(base.week_start > cut) & (base.week_start <= end)].dropna(subset=[f"y{h}"])
            m, k = _fit_h(tr, h)
            actual = (np.expm1(te[f"y{h}"]) * te["pop"] / 1e5).round()
            pred = m.predict(te[FEATS]) * te["pop"] / 1e5
            naive = (np.expm1(te.lag0) * te["pop"] / 1e5).round()  # persistence: next weeks look like this week
            lo, hi = nb_interval(pred, k)
            dm.backtest[h] = {"mae_model": float(np.mean(np.abs(pred - actual))),
                              "mae_naive": float(np.mean(np.abs(naive - actual))),
                              "coverage80": float(np.mean((actual >= lo) & (actual <= hi)))}
    return dm


def endemic_channel(dw: pd.DataFrame) -> pd.DataFrame:
    hist = dw[dw.iso_year.isin(CHANNEL_YEARS) & (dw.iso_week <= 52)]
    ch = hist.groupby(["lgu_psgc", "iso_week"]).cases.agg(
        median="median", q75=lambda s: s.quantile(0.75), mean="mean", sd="std").reset_index()
    ch["epidemic"] = ch["mean"] + 2 * ch["sd"]
    for c in ("median", "q75", "epidemic"):
        ch[c] = ch.groupby("lgu_psgc")[c].transform(lambda s: s.rolling(3, center=True, min_periods=1).mean())
    ch["q75"] = np.maximum(ch.q75, ch["median"] + 0.5)
    ch["epidemic"] = np.maximum(ch.epidemic, ch.q75 + 1.0)
    return ch


def forecast(dm: DengueModel, feat: pd.DataFrame, channel: pd.DataFrame) -> pd.DataFrame:
    last = feat.sort_values("week_start").groupby("lgu_psgc").tail(1).dropna(subset=FEATS)
    rows = []
    for h in HORIZONS:
        mu = dm.models[h].predict(last[FEATS]).clip(min=0) * last["pop"].to_numpy() / 1e5
        lo, hi = nb_interval(mu, dm.dispersion[h])
        wk = last.week_start + pd.Timedelta(weeks=h)
        rows.append(pd.DataFrame({"lgu_psgc": last.lgu_psgc.to_numpy(), "lgu": last.lgu.to_numpy(), "h": h,
                                  "week_start": wk.to_numpy(), "iso_week": wk.dt.isocalendar().week.to_numpy().astype(int),
                                  "p10": lo, "p50": mu, "p90": hi}))
    fc = pd.concat(rows, ignore_index=True)
    fc["iso_week"] = fc.iso_week.clip(upper=52)
    fc = fc.merge(channel, on=["lgu_psgc", "iso_week"], how="left")
    fc["p90"] = np.maximum(fc.p90, fc.p50); fc["p10"] = np.minimum(fc.p10, fc.p50)
    return fc


def status_table(fc: pd.DataFrame, dw: pd.DataFrame, channel: pd.DataFrame, lgus: pd.DataFrame) -> pd.DataFrame:
    last_w = dw.week_start.max()
    recent = dw[dw.week_start > last_w - pd.Timedelta(weeks=4)].groupby("lgu_psgc").cases.sum()
    nxt = fc.groupby("lgu_psgc").agg(fc4_p50=("p50", "sum"), fc4_p90=("p90", "sum"),
                                     thr4=("epidemic", "sum"), q75_4=("q75", "sum"), med4=("median", "sum"))
    out = lgus[["psgc", "lgu", "province", "population", "gida"]].set_index("psgc").join(nxt)
    out["last4_cases"] = recent.reindex(out.index).fillna(0).astype(int)
    wk = dw[dw.week_start > last_w - pd.Timedelta(weeks=4)][["lgu_psgc", "iso_week"]].drop_duplicates()
    ch_now = wk.merge(channel, on=["lgu_psgc", "iso_week"]).groupby("lgu_psgc")[["q75", "epidemic"]].sum()
    out["thr_now"] = ch_now.epidemic.reindex(out.index)
    out["q75_now"] = ch_now.q75.reindex(out.index)
    level = lambda v, q75, thr: np.select([(v >= thr) & (v >= 4), (v >= q75) & (v >= 4)], [2, 1], 0)  # min 4 cases
    out["level_now"] = level(out.last4_cases, out.q75_now, out.thr_now)
    out["level_next"] = level(out.fc4_p50, out.q75_4, out.thr4)
    out["ratio_to_threshold"] = np.maximum(out.fc4_p50 / out.thr4, out.last4_cases / out.thr_now).round(2)
    names = np.array(["Expected", "Alert", "Epidemic"])
    out["status_now"] = names[out.level_now]
    out["status_next"] = names[out.level_next]
    out["status"] = names[np.maximum(out.level_now, out.level_next)]
    out["fc4_per_100k"] = (out.fc4_p50 / out.population * 1e5).round(1)
    return out.reset_index().rename(columns={"index": "psgc"})
