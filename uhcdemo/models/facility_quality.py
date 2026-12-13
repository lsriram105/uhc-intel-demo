"""DISCOVER: clean the provider universe, then map service coverage.

Three layers, each producing a plain-English reason code a person can check:
  1. Validation rules (missing/implausible values, expired licence, impossible services)
  2. Duplicate detection (fuzzy name + same type + within 1.5 km, same LGU)
  3. Anomaly score (Isolation Forest on facility profile) for things no rule anticipated
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from sklearn.ensemble import IsolationForest

from ..datasource import manifest

LON_RANGE, LAT_RANGE = (121.3, 124.4), (6.6, 8.9)
SVC = ["svc_lab", "svc_xray", "svc_cxr_ai", "svc_dialysis", "svc_er", "svc_tb_dots"]
BED_LIMIT = {"Barangay Health Station": 0, "Rural Health Unit": 15, "Private Clinic": 10,
             "Pharmacy": 0, "Dialysis Clinic": 40, "Hospital": 600}


def _norm(name: str) -> str:
    s = name.lower()
    for a, b in (("rhu", "rural health unit"), ("med. ctr.", "medical center"), ("fam ", "family "), ("(main)", "")):
        s = s.replace(a, b)
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"(.)\1+", r"\1", s)).strip()


def _km(lon1, lat1, lon2, lat2):
    return 111.32 * np.hypot((lon1 - lon2) * np.cos(np.radians((lat1 + lat2) / 2)), lat1 - lat2)


def assess_quality(fac: pd.DataFrame) -> pd.DataFrame:
    df = fac.copy()
    as_of = pd.Timestamp(manifest().get("as_of_week_start", "2026-12-07"))
    reasons = [[] for _ in range(len(df))]

    def flag(mask, text):
        for i in np.flatnonzero(mask.to_numpy()):
            reasons[i].append(text)

    flag(df.lon.isna() | df.lat.isna(), "Missing coordinates")
    out = df.lon.notna() & ~(df.lon.between(*LON_RANGE) & df.lat.between(*LAT_RANGE))
    flag(out, "Coordinates outside the region (possible lat/lon swap)")
    flag(df.beds < 0, "Negative bed count")
    flag(df.beds > df.facility_type.map(BED_LIMIT).fillna(600), "Bed count implausible for facility type")
    flag(df.facility_type.eq("Barangay Health Station") & df.svc_dialysis, "Dialysis listed at a BHS")
    flag(df.license_expiry.notna() & (df.license_expiry < as_of), "Licence expired")
    flag(df.last_updated < as_of - pd.Timedelta(days=730), "Record not updated in 2+ years")

    # duplicates: same LGU + type, near-identical normalised name, within 1.5 km
    df["duplicate_of"] = None
    norm = df.facility_name.map(_norm)
    for _, g in df.groupby(["lgu_psgc", "facility_type"]):
        idx = g.index.to_list()
        for a_i, a in enumerate(idx):
            for b in idx[a_i + 1:]:
                if df.at[b, "duplicate_of"] is not None:
                    continue
                if re.findall(r"\d+", norm[a]) != re.findall(r"\d+", norm[b]):
                    continue  # 'BHS 01' and 'BHS 02' are different facilities
                sim = fuzz.token_sort_ratio(norm[a], norm[b])
                if sim < 90:
                    continue
                d = _km(df.at[a, "lon"], df.at[a, "lat"], df.at[b, "lon"], df.at[b, "lat"])
                if np.isnan(d) or d < 1.5:
                    df.at[b, "duplicate_of"] = df.at[a, "facility_id"]
                    reasons[df.index.get_loc(b)].append(
                        f"Likely duplicate of {df.at[a, 'facility_id']} (name similarity {sim:.0f}%)")

    # anomaly score for profiles no rule covers
    X = pd.DataFrame({
        "beds": df.beds.clip(-10, 1000),
        "n_svc": df[SVC].sum(axis=1),
        "type": df.facility_type.astype("category").cat.codes,
        "er_no_hosp": (df.svc_er & ~df.facility_type.eq("Hospital")).astype(int),
    })
    iso = IsolationForest(n_estimators=200, contamination=0.02, random_state=7).fit(X)
    df["anomaly_score"] = (-iso.score_samples(X)).round(3)
    thr = np.quantile(df.anomaly_score, 0.985)
    flag(df.anomaly_score >= thr, "Unusual facility profile (anomaly model)")

    df["dq_reasons"] = ["; ".join(r) for r in reasons]
    df["dq_flag_count"] = [len(r) for r in reasons]
    severe = df.dq_reasons.str.contains("duplicate|Missing coord|outside|Negative|implausible|Dialysis listed", case=False)
    df["dq_status"] = np.where(severe, "Fix before use", np.where(df.dq_flag_count > 0, "Review", "Clean"))
    return df


def coverage_by_lgu(lgus: pd.DataFrame, fac_q: pd.DataFrame) -> pd.DataFrame:
    """Per-LGU service availability using only records that pass validation."""
    ok = fac_q[(fac_q.dq_status != "Fix before use")]
    g = ok.groupby("lgu_psgc")
    out = lgus[["psgc", "lgu", "province", "population", "lon", "lat", "gida", "travel_min_hospital"]].copy()
    out["facilities_clean"] = out.psgc.map(g.size()).fillna(0).astype(int)
    out["hospital_beds"] = out.psgc.map(ok[ok.facility_type.eq("Hospital")].groupby("lgu_psgc").beds.sum()).fillna(0)
    for s in ("svc_xray", "svc_er", "svc_dialysis", "svc_cxr_ai", "svc_lab"):
        out[s.replace("svc_", "has_")] = out.psgc.map(g[s].any()).fillna(False).astype(bool)
    out["beds_per_10k"] = (out.hospital_beds / out.population * 1e4).round(1)
    # nearest dialysis (km) from LGU centre, using clean records with coordinates
    dia = ok[ok.svc_dialysis & ok.lon.notna()]
    out["km_to_dialysis"] = [float(np.min(_km(r.lon, r.lat, dia.lon.to_numpy(), dia.lat.to_numpy()))) if len(dia) else np.nan
                             for r in out.itertuples()]
    out["km_to_dialysis"] = out.km_to_dialysis.round(1)
    gaps = (~out.has_xray).astype(int) + (~out.has_er).astype(int) + (out.km_to_dialysis > 40).astype(int) + (~out.has_lab).astype(int)
    out["service_gaps"] = gaps
    return out
