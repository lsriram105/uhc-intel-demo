"""PRIORITIZE: an explainable, adjustable risk score and a fair allocation.

The score is deliberately transparent: each indicator is scaled 0-1 across LGUs,
multiplied by a weight the user controls, and summed to 0-100. Every point of an
LGU's score can be traced to one indicator, so the ranking can be explained to a
mayor. The allocator then places scarce units (e.g. mobile CXR + dengue response
teams) by score, with an optional equity floor for GIDAs.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

INDICATORS = {
    "tb": ("Missed TB cases", "Estimated missing TB cases per 100k (model)"),
    "dengue": ("Dengue outlook", "4-week forecast vs epidemic threshold (model)"),
    "access": ("Access gap", "Travel time to hospital and missing services"),
    "finance": ("Financial vulnerability", "Poverty incidence and low YAKAP enrolment"),
    "data": ("Data gaps", "Share of facility records that fail validation"),
}
DEFAULT_WEIGHTS = {"tb": 30, "dengue": 25, "access": 20, "finance": 15, "data": 10}


def _scale(s: pd.Series) -> pd.Series:
    lo, hi = s.quantile(0.02), s.quantile(0.98)
    return ((s - lo) / (hi - lo if hi > lo else 1)).clip(0, 1)


def build_indicators(lgus, tb_est, dengue_status, coverage, fac_q) -> pd.DataFrame:
    df = lgus[["psgc", "lgu", "province", "population", "gida", "poverty_pct", "yakap_enrol_pct",
               "travel_min_hospital", "lon", "lat"]].copy()
    df = df.merge(tb_est[["psgc", "missing_per_100k", "missing_cases"]], on="psgc", how="left")
    df = df.merge(dengue_status[["psgc", "ratio_to_threshold", "status"]], on="psgc", how="left")
    df = df.merge(coverage[["psgc", "service_gaps"]], on="psgc", how="left")
    bad = fac_q.assign(bad=fac_q.dq_status.ne("Clean")).groupby("lgu_psgc").bad.mean()
    df["bad_record_share"] = df.psgc.map(bad).fillna(0)
    df["x_tb"] = _scale(df.missing_per_100k)
    df["x_dengue"] = _scale(df.ratio_to_threshold.fillna(0))
    df["x_access"] = _scale(0.6 * _scale(df.travel_min_hospital) + 0.4 * _scale(df.service_gaps))
    df["x_finance"] = _scale(0.6 * _scale(df.poverty_pct) + 0.4 * _scale(-df.yakap_enrol_pct))
    df["x_data"] = _scale(df.bad_record_share)
    return df


def score(ind: pd.DataFrame, weights: dict) -> pd.DataFrame:
    total = sum(max(v, 0) for v in weights.values()) or 1
    df = ind.copy()
    df["score"] = 0.0
    for k in INDICATORS:
        df[f"c_{k}"] = 100 * df[f"x_{k}"] * max(weights.get(k, 0), 0) / total
        df["score"] += df[f"c_{k}"]
    df["score"] = df.score.round(1)
    df["rank"] = df.score.rank(ascending=False, method="first").astype(int)
    return df.sort_values("rank")


RANK_BY = {"score": "Risk score (need per person)", "population": "Population size",
           "missing_cases": "Missed TB cases (raw count)"}


def allocate(scored: pd.DataFrame, units: int, gida_min_share: float = 0.0, by: str = "score") -> pd.DataFrame:
    """Give one unit per LGU in ranking order (need score, population or raw counts).
    Equity floor: GIDAs receive at least `gida_min_share` of the units (rounded up)."""
    df = scored.sort_values(by, ascending=False).copy()
    df["allocated"] = False
    if gida_min_share > 0:
        floor = min(math.ceil(units * gida_min_share), int(df.gida.sum()))
        df.loc[df[df.gida].head(floor).index, "allocated"] = True
    remaining = units - int(df.allocated.sum())
    if remaining > 0:
        df.loc[df[~df.allocated].head(remaining).index, "allocated"] = True
    return df


def explain(row: pd.Series) -> str:
    parts = sorted(((row[f"c_{k}"], INDICATORS[k][0]) for k in INDICATORS), reverse=True)
    top = [f"{name} ({pts:.0f} pts)" for pts, name in parts if pts >= 1][:3]
    return "Driven by " + ", ".join(top) if top else "Low on every indicator"
