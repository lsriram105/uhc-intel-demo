"""Runs every model once and caches the results for all pages.

Trained models are stored in data/model_cache (joblib). If the cache is missing
or was written by a different scikit-learn version, models are retrained, so the
app always starts. Train ahead of deployment with:  python scripts/train_models.py
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
import sklearn

from . import datasource as ds
from .models import dedup, dengue_forecast, facility_quality, risk_index, tb_burden

log = logging.getLogger("uhcdemo")
CACHE = Path(__file__).resolve().parents[1] / "data" / "model_cache"


def _cached(name: str, builder):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{name}.joblib"
    if path.exists():
        try:
            blob = joblib.load(path)
            if blob.get("sklearn") == sklearn.__version__:
                return blob["model"]
        except Exception as exc:  # stale or incompatible cache: retrain
            log.warning("Retraining %s (%s)", name, exc)
    t = time.time()
    model = builder()
    joblib.dump({"sklearn": sklearn.__version__, "model": model}, path)
    log.info("Trained %s in %.1fs", name, time.time() - t)
    return model


@dataclass
class Results:
    lgus: pd.DataFrame
    facilities: pd.DataFrame
    coverage: pd.DataFrame
    tb_model: tb_burden.TBModel
    tb: pd.DataFrame
    dengue: pd.DataFrame
    dengue_model: dengue_forecast.DengueModel
    channel: pd.DataFrame
    forecast: pd.DataFrame
    dengue_status: pd.DataFrame
    indicators: pd.DataFrame
    members: pd.DataFrame
    pairs: pd.DataFrame
    member_summary: dict


@lru_cache(maxsize=1)
def results() -> Results:
    t0 = time.time()
    lgus = ds.table("lgus")
    fac_q = facility_quality.assess_quality(ds.table("facilities"))
    cov = facility_quality.coverage_by_lgu(lgus, fac_q)

    screening = ds.table("tb_screening")
    tbm = _cached("tb_model", lambda: tb_burden.fit(screening))
    tb = tb_burden.estimate(tbm, lgus, ds.table("tb_notifications"))

    dw = ds.table("dengue_weekly")
    feat = dengue_forecast.features(dw, lgus)
    dm = _cached("dengue_model", lambda: dengue_forecast.fit(feat))
    ch = dengue_forecast.endemic_channel(dw)
    fc = dengue_forecast.forecast(dm, feat, ch)
    status = dengue_forecast.status_table(fc, dw, ch, lgus)

    ind = risk_index.build_indicators(lgus, tb, status, cov, fac_q)
    mem, pairs, summ = dedup.run(ds.table("members"))
    log.info("All models ready in %.1fs", time.time() - t0)
    return Results(lgus, fac_q, cov, tbm, tb, dw, dm, ch, fc, status, ind, mem, pairs, summ)
