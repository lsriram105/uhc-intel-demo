"""Generate the synthetic datasets that back the demo.

Everything here is SYNTHETIC. The LGU boundaries are real (PSA/NAMRIA via the
MIT-licensed faeldon/philippines-json-maps project); every number attached to
them (population, facilities, TB, dengue, members) is simulated with a fixed seed,
shaped to resemble the kinds of tables IQVIA would supply:

  lgus.csv              LGU master with socio-demographic and access attributes
  facilities.csv        Provider universe (facility master) with planted data issues
  tb_screening.csv      Active case-finding (portable CXR + AI) screening events
  tb_notifications.csv  Annual notified TB cases per LGU
  dengue_weekly.csv     Weekly dengue cases and rainfall per LGU, 2019 to Dec 2026
  members.csv           Member registry extract from four source datasets

Run:  python scripts/generate_data.py
"""
from __future__ import annotations

import json
import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 2026
ROOT = Path(__file__).resolve().parents[1]
GEO = ROOT / "data" / "geo" / "zamboanga_peninsula.geojson"
OUT = ROOT / "data" / "synthetic"
AS_OF = date(2026, 12, 7)  # Monday of the last complete epi week before the demo

rng = np.random.default_rng(SEED)

HUBS = {  # name -> (lon, lat) of referral hubs, used for remoteness
    "City of Zamboanga": None, "City of Pagadian": None,
    "City of Dipolog": None, "Ipil": None,
}
CITY_POP = {"City of Zamboanga": 1_010_000, "City of Pagadian": 222_000,
            "City of Dipolog": 141_000, "City of Dapitan": 89_000, "Ipil": 91_000}


# --------------------------------------------------------------------------- geo
def _ring_centroid(ring):
    a = cx = cy = 0.0
    for (x0, y0), (x1, y1) in zip(ring, ring[1:] + ring[:1]):
        c = x0 * y1 - x1 * y0
        a += c; cx += (x0 + x1) * c; cy += (y0 + y1) * c
    if abs(a) < 1e-12:
        xs, ys = zip(*ring)
        return sum(xs) / len(xs), sum(ys) / len(ys), 0.0
    return cx / (3 * a), cy / (3 * a), abs(a / 2)


def centroid(geom):
    polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
    best = max((_ring_centroid(p[0]) for p in polys), key=lambda t: t[2])
    return best[0], best[1]


def haversine_km(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(np.radians, (lon1, lat1, lon2, lat2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


# --------------------------------------------------------------------------- LGUs
def make_lgus() -> pd.DataFrame:
    gj = json.loads(GEO.read_text())
    rows = []
    for f in gj["features"]:
        p = f["properties"]
        lon, lat = centroid(f["geometry"])
        rows.append({**p, "lon": round(lon, 5), "lat": round(lat, 5)})
    df = pd.DataFrame(rows)
    hubs = df[df.lgu.isin(HUBS)][["lon", "lat"]].to_numpy()
    d = np.min([haversine_km(df.lon, df.lat, hx, hy) for hx, hy in hubs], axis=0)
    df["dist_hub_km"] = d.round(1)

    pop = []
    for _, r in df.iterrows():
        if r.lgu in CITY_POP:
            pop.append(CITY_POP[r.lgu])
        else:
            base = rng.lognormal(math.log(32_000), 0.38)
            pop.append(int(base * (1.25 if r.dist_hub_km < 30 else 1.0)))
    df["population"] = pop
    df["density"] = (df.population / df.area_km2.clip(lower=20)).round(1)
    city = df.is_city | df.lgu.eq("Ipil")
    df["urban_pct"] = np.clip(np.where(city, rng.normal(78, 8, len(df)),
                                       rng.normal(24, 9, len(df)) - 0.08 * df.dist_hub_km), 5, 97).round(1)
    remote = (df.dist_hub_km - df.dist_hub_km.mean()) / df.dist_hub_km.std()
    df["poverty_pct"] = np.clip(28 + 9 * remote + rng.normal(0, 6, len(df)) - 14 * city, 6, 68).round(1)
    df["malnutrition_pct"] = np.clip(19 + 0.35 * (df.poverty_pct - 28) + rng.normal(0, 3, len(df)), 6, 45).round(1)
    df["smoking_pct"] = np.clip(rng.normal(23, 3.5, len(df)), 14, 34).round(1)
    df["travel_min_hospital"] = np.clip(12 + 1.55 * df.dist_hub_km + rng.normal(0, 12, len(df))
                                        - 10 * city, 8, 260).round(0)
    score = remote + 0.04 * (df.poverty_pct - 28) - 0.01 * np.log(df.density)
    df["gida"] = (score >= np.quantile(score, 0.76)) & ~city
    df["yakap_enrol_pct"] = np.clip(52 - 0.18 * df.dist_hub_km + 10 * city + rng.normal(0, 7, len(df)), 14, 88).round(1)
    df["crowding_idx"] = np.clip(rng.normal(4.6, 0.5, len(df)) + 0.01 * df.poverty_pct, 3.5, 6.8).round(2)
    return df


# --------------------------------------------------------------------------- facilities
PRIV = ["St. Jude", "Mercy", "Holy Family", "Good Shepherd", "Sacred Heart", "Mabuhay",
        "Bayanihan", "Peninsula", "Sunrise", "New Hope", "Unity", "Lifeline", "Malasakit",
        "Silangan", "Kalinaw", "Bulawan", "Dagat", "Sampaguita"]


def make_facilities(lgus: pd.DataFrame) -> pd.DataFrame:
    recs = []

    def add(r, ftype, name, level=None, ownership="Public", beds=0, **svc):
        spread = 0.012 * math.sqrt(max(r.area_km2, 20))
        recs.append({
            "lgu_psgc": r.psgc, "lgu": r.lgu, "province": r.province,
            "facility_name": name, "facility_type": ftype, "hospital_level": level,
            "ownership": ownership, "beds": int(beds),
            "lon": round(r.lon + rng.normal(0, spread * 0.5), 5),
            "lat": round(r.lat + rng.normal(0, spread * 0.5), 5),
            "svc_lab": svc.get("lab", False), "svc_xray": svc.get("xray", False),
            "svc_cxr_ai": svc.get("cxr_ai", False), "svc_dialysis": svc.get("dialysis", False),
            "svc_er": svc.get("er", False), "svc_tb_dots": svc.get("tb_dots", False),
            "philhealth_yakap": svc.get("yakap", False),
        })

    for _, r in lgus.iterrows():
        short = r.lgu.replace("City of ", "")
        big = r.lgu in CITY_POP
        n_rhu = 1 + int(r.population // 70_000)
        for i in range(n_rhu):
            add(r, "Rural Health Unit", f"{short} {'City Health Office' if r.is_city else 'Rural Health Unit'}{'' if i == 0 else ' ' + str(i + 1)}",
                lab=rng.random() < 0.72, xray=rng.random() < 0.12, cxr_ai=rng.random() < (0.1 if r.gida else 0.18),
                tb_dots=rng.random() < 0.96, yakap=rng.random() < 0.9)
        for i in range(max(3, int(r.population / rng.uniform(2800, 4200)))):
            add(r, "Barangay Health Station", f"{short} BHS {i + 1:02d}", tb_dots=rng.random() < 0.2)
        lv = {"City of Zamboanga": [3, 3, 2, 2, 2, 1, 1, 1, 1], "City of Pagadian": [3, 2, 2, 1],
              "City of Dipolog": [3, 2, 1, 1], "City of Dapitan": [2, 1], "Ipil": [2, 1, 1]}.get(r.lgu)
        if lv is None:
            p = 0.22 + (0.25 if r.population > 40_000 else 0) - (0.08 if r.gida else 0)
            lv = [1] if rng.random() < p else []
        for j, L in enumerate(lv):
            own = "Public" if j % 2 == 0 else "Private"
            nm = (f"{short} {'Provincial' if L >= 2 and own == 'Public' else 'District'} Hospital"
                  if own == "Public" else f"{rng.choice(PRIV)} Medical Center {short}")
            if j >= 2:
                nm += f" {j}"
            beds = {1: rng.integers(10, 35), 2: rng.integers(60, 160), 3: rng.integers(200, 420)}[L]
            add(r, "Hospital", nm, level=L, ownership=own, beds=beds, lab=True,
                xray=L >= 2 or rng.random() < 0.55, er=True, dialysis=L >= 2 and rng.random() < 0.6,
                tb_dots=rng.random() < 0.5, yakap=False)
        n_dia = {"City of Zamboanga": 6, "City of Pagadian": 3, "City of Dipolog": 2, "City of Dapitan": 1, "Ipil": 1}.get(r.lgu, 1 if (r.population > 50_000 and rng.random() < 0.4) else 0)
        for i in range(n_dia):
            add(r, "Dialysis Clinic", f"{rng.choice(PRIV)} Dialysis Center {short}{'' if i == 0 else ' ' + str(i + 1)}",
                ownership="Private", beds=int(rng.integers(6, 24)), dialysis=True)
        for i in range(int(r.population / 9000) + (6 if big else 0)):
            add(r, "Private Clinic", f"{rng.choice(PRIV)} Family Clinic {short} {i + 1}", ownership="Private",
                lab=rng.random() < 0.3, yakap=rng.random() < 0.35)
        for i in range(max(1, int(r.population / 7000))):
            add(r, "Pharmacy", f"{rng.choice(PRIV)} Pharmacy {short} {i + 1}", ownership="Private")

    df = pd.DataFrame(recs)
    n = len(df)
    start = date(2026, 8, 15)
    df["license_expiry"] = [start + timedelta(days=int(x)) for x in rng.integers(0, 1100, n)]
    df.loc[df.facility_type.eq("Barangay Health Station"), "license_expiry"] = pd.NaT
    df["last_updated"] = [AS_OF - timedelta(days=int(x)) for x in rng.gamma(2.0, 120, n)]
    df["source"] = "Provider universe (synthetic)"

    # ---- planted data-quality problems (what the Discover page must catch) ----
    idx = rng.choice(df.index[df.facility_type.isin(["Rural Health Unit", "Private Clinic", "Hospital", "Pharmacy"])], 34, replace=False)
    dups = df.loc[idx].copy()

    def variant(s):
        choices = [s.upper(), s.replace("Rural Health Unit", "RHU").replace("Medical Center", "Med. Ctr."),
                   s.replace("Family Clinic", "Fam Clinic"), s + " (Main)", s.replace("a", "aa", 1)]
        return str(rng.choice(choices))
    dups["facility_name"] = [variant(s) for s in dups.facility_name]
    dups["lon"] += rng.normal(0, 0.0008, len(dups)); dups["lat"] += rng.normal(0, 0.0008, len(dups))
    dups["source"] = "Provider universe (synthetic) - secondary feed"
    df = pd.concat([df, dups], ignore_index=True)
    m = rng.choice(df.index, 14, replace=False); df.loc[m, ["lon", "lat"]] = np.nan
    s = rng.choice(df.index.difference(m), 4, replace=False)
    df.loc[s, ["lon", "lat"]] = df.loc[s, ["lat", "lon"]].to_numpy()
    h = rng.choice(df.index[df.facility_type.eq("Rural Health Unit")], 3, replace=False); df.loc[h, "beds"] = [450, 380, 999]
    b = rng.choice(df.index[df.facility_type.eq("Barangay Health Station")], 4, replace=False); df.loc[b, "svc_dialysis"] = True
    k = rng.choice(df.index[df.facility_type.eq("Hospital")], 2, replace=False); df.loc[k, "beds"] = -5
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    df.insert(0, "facility_id", [f"FAC-{i:05d}" for i in range(1, len(df) + 1)])
    return df


# --------------------------------------------------------------------------- TB
TB_FEATURES = ["poverty_pct", "log_density", "malnutrition_pct", "smoking_pct", "crowding_idx", "travel_min_hospital", "urban_pct"]


def true_tb_incidence(f: pd.DataFrame) -> np.ndarray:
    """Hidden data-generating process: expected TB incidence per 100k."""
    return 520 * np.exp(0.018 * (f.poverty_pct - 28) + 0.07 * (f.log_density - 5)
                        + 0.025 * (f.malnutrition_pct - 19) + 0.02 * (f.smoking_pct - 23)
                        + 0.22 * (f.crowding_idx - 4.9) + 0.0012 * (f.travel_min_hospital - 60))


def make_tb(lgus: pd.DataFrame, fac: pd.DataFrame):
    L = lgus.assign(log_density=np.log(lgus.density))
    ev = []
    for i in range(780):
        r = L.sample(1, random_state=int(rng.integers(1e9))).iloc[0]
        site = {
            "poverty_pct": np.clip(r.poverty_pct + rng.normal(0, 6), 3, 80),
            "log_density": r.log_density + rng.normal(0, 0.6),
            "malnutrition_pct": np.clip(r.malnutrition_pct + rng.normal(0, 3), 3, 55),
            "smoking_pct": np.clip(r.smoking_pct + rng.normal(0, 2.5), 10, 40),
            "crowding_idx": np.clip(r.crowding_idx + rng.normal(0, 0.35), 3, 7.5),
            "travel_min_hospital": np.clip(r.travel_min_hospital + rng.normal(0, 15), 5, 300),
            "urban_pct": np.clip(r.urban_pct + rng.normal(0, 8), 0, 100),
        }
        lam = true_tb_incidence(pd.DataFrame([site])).iloc[0] * rng.lognormal(0, 0.12)
        screened = int(rng.integers(250, 1600))
        ev.append({"event_id": f"ACF-{i + 1:04d}", "lgu_psgc": r.psgc, "lgu": r.lgu,
                   "screen_date": (date(2024, 1, 8) + timedelta(days=int(rng.integers(0, 1060)))).isoformat(),
                   "modality": "Portable CXR + AI (CAD)", "screened": screened,
                   "confirmed_tb": int(rng.poisson(screened * lam / 1e5 * 1.0)),
                   **{k: round(float(v), 3) for k, v in site.items()}})
    screening = pd.DataFrame(ev)

    has_cxr = fac[fac.svc_xray | fac.svc_cxr_ai].groupby("lgu_psgc").size()
    L["xray_sites"] = L.psgc.map(has_cxr).fillna(0)
    detection = np.clip(0.88 - 0.0016 * (L.travel_min_hospital - 20) - 0.10 * L.gida
                        + 0.05 * np.minimum(L.xray_sites, 3) + rng.normal(0, 0.04, len(L)), 0.38, 0.93)
    notif = []
    for yr in (2023, 2024, 2025):
        exp_cases = true_tb_incidence(L) * L.population / 1e5 * (1 + 0.03 * (yr - 2024))
        notif.append(pd.DataFrame({"lgu_psgc": L.psgc, "lgu": L.lgu, "year": yr,
                                   "notified_cases": rng.poisson(exp_cases * detection)}))
    return screening, pd.concat(notif, ignore_index=True)


# --------------------------------------------------------------------------- dengue
def make_dengue(lgus: pd.DataFrame) -> pd.DataFrame:
    weeks = pd.date_range("2019-01-07", AS_OF, freq="7D")
    W = len(weeks)
    woy = weeks.isocalendar().week.to_numpy().astype(int)
    years = weeks.year.to_numpy()
    zone = {"Zamboanga City": 0.75, "Zamboanga Sibugay": 1.0, "Zamboanga del Sur": 1.1, "Zamboanga del Norte": 1.05}
    rain_prov = {}
    for p, z in zone.items():
        seas = 32 + 38 * np.exp(-((woy - 32) / 11.0) ** 2) + 14 * np.exp(-((woy - 46) / 4.5) ** 2)
        rain_prov[p] = np.round(z * seas * rng.gamma(2.2, 1 / 2.2, W), 1)
    year_eff = {2019: 0.85, 2020: -0.25, 2021: -0.35, 2022: 0.45, 2023: 0.05, 2024: 0.3, 2025: 0.0, 2026: 0.15}
    outbreak = {"Ipil": 26, "Sindangan": 22, "Kabasalan": 15, "Molave": 12, "City of Pagadian": 8}  # planted late-2026 surge
    out = []
    for _, r in lgus.iterrows():
        rain = rain_prov[r.province]
        ranom = (rain - rain.mean()) / rain.std()
        mu = -1.6 + 0.22 * np.log(r.density) + 0.006 * r.urban_pct + rng.normal(0, 0.18)
        x = mu
        cases = np.zeros(W, int)
        # historical local outbreaks (any season): ramp up, plateau, decline
        local = np.zeros(W)
        for yr in range(2019, 2026):
            if rng.random() < 0.16:
                start = int(np.flatnonzero(years == yr)[0] + rng.integers(0, 46))
                dur, peak = int(rng.integers(6, 15)), rng.uniform(8, 30)
                shape = np.sin(np.linspace(0, np.pi, dur)) ** 0.7
                local[start:start + dur] += peak * shape[: max(0, min(dur, W - start))]
        for t in range(W):
            seas = 1.25 * np.exp(-((woy[t] - 33) / 7.5) ** 2) - 0.25
            target = mu + seas + year_eff[int(years[t])]
            lagr = ranom[t - 6] if t >= 6 else 0
            x = 0.78 * x + 0.22 * target + 0.06 * lagr + rng.normal(0, 0.11)
            lam = r.population / 1e5 * (np.exp(x) * 1.6 + local[t])
            if r.lgu in outbreak and weeks[t] >= pd.Timestamp("2026-10-12"):
                wk = (weeks[t] - pd.Timestamp("2026-10-12")).days / 7
                lam += r.population / 1e5 * outbreak[r.lgu] * min(wk / 8, 1.15) ** 2
            cases[t] = rng.negative_binomial(6, 6 / (6 + lam)) if lam > 0 else 0
        out.append(pd.DataFrame({"lgu_psgc": r.psgc, "lgu": r.lgu, "province": r.province,
                                 "week_start": weeks.date, "iso_year": weeks.isocalendar().year.to_numpy(),
                                 "iso_week": woy, "cases": cases, "rainfall_mm": rain}))
    return pd.concat(out, ignore_index=True)


# --------------------------------------------------------------------------- members
LAST = ["SANTOS", "REYES", "CRUZ", "BAUTISTA", "GARCIA", "MENDOZA", "TORRES", "RAMOS", "FLORES", "VILLANUEVA",
        "AQUINO", "CASTRO", "NAVARRO", "SALVADOR", "DELA CRUZ", "FERNANDEZ", "LIM", "TAN", "ABUBAKAR", "HASSAN",
        "SALI", "JAMIRI", "ALIH", "MOHAMMAD", "PALMA", "ENRIQUEZ", "CABAHUG", "LUMAPAS", "MONTERO", "OCAMPO",
        "SUMAGAYSAY", "GONZAGA", "DUMAGUING", "ATILLO", "BELLO", "CAMINS", "DELOS SANTOS", "ESPINOSA", "ROJAS", "YBANEZ"]
FIRST_F = ["MARIA CRISTINA", "ANA", "JOCELYN", "ROSALIE", "MARICEL", "GRACE", "NORHANA", "AISHA", "JASMINE", "LORNA",
           "MARIA LUISA", "CHERRY", "ANGELICA", "FATIMA", "REMEDIOS", "MYLENE", "JOY", "SARAH", "NURSIA", "CORAZON"]
FIRST_M = ["JOSE", "JUAN CARLO", "MARK", "ROMMEL", "JUNREY", "ABDUL", "MOHAMMAD ALI", "RAMON", "ERNESTO", "JOHN PAUL",
           "ARNEL", "BENJIE", "RICARDO", "HASSAN", "DANILO", "ROGELIO", "NOEL", "ALVIN", "JAYSON", "EDGARDO"]
MIDDLE = LAST + ["ALONZO", "BALDEMOR", "CORPUZ", "DIAZ", "ESTRADA", "GOMEZ"]
DATASETS = ["DS1 Member registry", "DS2 YAKAP enrolment", "DS3 LGU indigent list", "DS4 Claims extract"]


def make_members(lgus: pd.DataFrame) -> pd.DataFrame:
    people = []
    for i in range(1150):
        sex = "F" if rng.random() < 0.52 else "M"
        dob = date(1940, 1, 1) + timedelta(days=int(rng.integers(0, 30000)))
        lgu = lgus.sample(1, random_state=int(rng.integers(1e9))).iloc[0]
        people.append({"last_name": str(rng.choice(LAST)), "first_name": str(rng.choice(FIRST_F if sex == "F" else FIRST_M)),
                       "middle_name": str(rng.choice(MIDDLE)), "dob": dob, "sex": sex,
                       "address": f"Purok {int(rng.integers(1, 9))}, Barangay {int(rng.integers(1, 30)):02d}, {lgu.lgu.replace('City of ', '')}, {lgu.province}"})
    rows = []
    for pid, p in enumerate(people):
        base = {**p, "dataset": str(rng.choice(DATASETS))}
        rows.append(base)
        u = rng.random()
        if u < 0.20:  # exact copy in another dataset
            rows.append({**p, "dataset": str(rng.choice(DATASETS))})
        elif u < 0.27:  # near duplicate
            q = dict(p); q["dataset"] = str(rng.choice(DATASETS))
            kind = rng.integers(0, 6)
            if kind == 0 and q["first_name"].startswith("MARIA "):
                q["first_name"] = q["first_name"].replace("MARIA ", "MA. ")
            elif kind == 1:
                n = q["last_name"]; j = int(rng.integers(1, len(n) - 1)); q["last_name"] = n[:j] + n[j + 1:]
            elif kind == 2:
                q["middle_name"] = q["middle_name"][0] + "."
            elif kind == 3 and q["dob"].day <= 12:
                q["dob"] = date(q["dob"].year, q["dob"].day, q["dob"].month)
            elif kind == 4:
                q["address"] = q["address"].replace("Barangay", "Brgy.").replace("Purok", "Prk.")
            else:
                q["first_name"] = q["first_name"].title()
                q["address"] = q["address"].upper()
            rows.append(q)
        elif u < 0.32:  # data-quality problem
            q = dict(p); q["dataset"] = str(rng.choice(DATASETS))
            k = rng.integers(0, 3)
            if k == 0: q["dob"] = None
            elif k == 1: q["middle_name"] = str(rng.choice([".", "N/A", "-"]))
            else: q["dob"] = date(2027, 3, 4)
            rows.append(q)
    df = pd.DataFrame(rows).sample(frac=1, random_state=SEED).reset_index(drop=True)
    df.insert(0, "record_id", [f"REC-{i:05d}" for i in range(1, len(df) + 1)])
    return df


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lgus = make_lgus()
    fac = make_facilities(lgus)
    screening, notif = make_tb(lgus, fac)
    dengue = make_dengue(lgus)
    members = make_members(lgus)
    lgus.to_csv(OUT / "lgus.csv", index=False)
    fac.to_csv(OUT / "facilities.csv", index=False)
    screening.to_csv(OUT / "tb_screening.csv", index=False)
    notif.to_csv(OUT / "tb_notifications.csv", index=False)
    dengue.to_csv(OUT / "dengue_weekly.csv", index=False)
    members.to_csv(OUT / "members.csv", index=False)
    meta = {"generated_with_seed": SEED, "as_of_week_start": AS_OF.isoformat(), "synthetic": True,
            "rows": {"lgus": len(lgus), "facilities": len(fac), "tb_screening": len(screening),
                     "tb_notifications": len(notif), "dengue_weekly": len(dengue), "members": len(members)}}
    (OUT / "manifest.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
