"""INTEGRITY: one member, one PIN.

A five-step pipeline, mirroring the IQVIA x Artivatic.ai PhilHealth pilot design:
  1. Pre-process   normalise case, punctuation, common abbreviations (MA. -> MARIA)
  2. Validate      exclude records with missing/future birth dates or invalid names
  3. Match         exact key on 5 fields; fuzzy scoring within blocks (sex + birth year)
  4. Classify      Exact duplicate / Possible match (human review) / Unique
  5. Retain        every record keeps a plain-English reason code

The machine never merges a possible match: those go to a review queue.
"""
from __future__ import annotations

import re
from datetime import date

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

from ..datasource import manifest

ABBR = {r"\bMA\.?\s": "MARIA ", r"\bSTO\.?\s": "SANTO ", r"\bSTA\.?\s": "SANTA ", r"\bBRGY\.?": "BARANGAY",
        r"\bPRK\.?": "PUROK", r"\bJR\.?": "JR"}
INVALID_MIDDLE = {"", ".", "-", "N/A", "NA", "NONE"}
POSSIBLE_THRESHOLD = 86


def _clean(s) -> str:
    s = "" if pd.isna(s) else str(s).upper().strip()
    for pat, rep in ABBR.items():
        s = re.sub(pat, rep, s)
    return re.sub(r"\s+", " ", re.sub(r"[^A-Z0-9 ]", " ", s)).strip()


def run(members: pd.DataFrame):
    as_of = pd.Timestamp(manifest().get("as_of_week_start", "2026-12-07"))
    df = members.copy()
    for c in ("last_name", "first_name", "address"):
        df[f"n_{c}"] = df[c].map(_clean)
    df["n_middle"] = df.middle_name.map(lambda s: "" if pd.isna(s) else str(s).upper().strip())
    df["status"], df["reason"], df["group_id"] = "Unique", "No match found in any dataset", None

    # 2. validate
    bad = []
    for i, r in df.iterrows():
        why = []
        if pd.isna(r.dob):
            why.append("missing date of birth")
        elif r.dob > as_of:
            why.append("date of birth in the future")
        elif (as_of - r.dob).days / 365.25 > 110:
            why.append("implausible age")
        if r.n_middle in INVALID_MIDDLE:
            why.append(f"invalid middle name '{r.middle_name}'")
        if why:
            bad.append(i)
            df.at[i, "status"] = "Data-quality exclusion"
            df.at[i, "reason"] = "Excluded: " + ", ".join(why)
    valid = df.drop(index=bad)

    # 3a. exact key
    key = valid.n_last_name + "|" + valid.n_first_name + "|" + valid.n_middle.map(_clean) + "|" + valid.dob.dt.strftime("%Y-%m-%d") + "|" + valid.sex
    first = {}
    for i, k in key.items():
        if k in first:
            df.at[i, "status"] = "Exact duplicate"
            df.at[i, "group_id"] = df.at[first[k], "record_id"]
            df.at[i, "reason"] = f"Identical on all 5 key fields to {df.at[first[k], 'record_id']} after normalisation"
        else:
            first[k] = i

    # 3b. fuzzy within blocks among remaining uniques
    pool = df.loc[[i for i in first.values()]]
    pairs = []
    for _, g in pool.groupby([pool.sex, pool.dob.dt.year]):
        idx = g.index.to_list()
        for a_i, a in enumerate(idx):
            A = df.loc[a]
            for b in idx[a_i + 1:]:
                B = df.loc[b]
                ln = fuzz.ratio(A.n_last_name, B.n_last_name)
                if ln < 75:
                    continue
                fn = fuzz.token_sort_ratio(A.n_first_name, B.n_first_name)
                if fn < 75:
                    continue
                ma, mb = _clean(A.n_middle), _clean(B.n_middle)
                mn = 100 if ma == mb else (85 if ma[:1] == mb[:1] else 0)
                if A.dob == B.dob:
                    dob, dob_txt = 100, "same date of birth"
                elif A.dob.day == B.dob.month and A.dob.month == B.dob.day:
                    dob, dob_txt = 80, "day and month swapped"
                else:
                    continue
                addr = fuzz.token_set_ratio(A.n_address, B.n_address)
                s = 0.30 * ln + 0.25 * fn + 0.15 * mn + 0.20 * dob + 0.10 * addr
                if s >= POSSIBLE_THRESHOLD:
                    diffs = []
                    if A.last_name != B.last_name and ln < 100: diffs.append(f"last name {ln:.0f}% similar")
                    if A.first_name != B.first_name: diffs.append(f"first name '{A.first_name}' vs '{B.first_name}'")
                    if ma != mb: diffs.append(f"middle name '{A.middle_name}' vs '{B.middle_name}'")
                    if dob < 100: diffs.append(dob_txt)
                    if addr < 100: diffs.append(f"address {addr:.0f}% similar")
                    pairs.append({"pair_id": f"P{len(pairs) + 1:03d}", "record_a": A.record_id, "record_b": B.record_id,
                                  "score": round(s, 1), "why": "; ".join(diffs) or "formatting differences only",
                                  "dataset_a": A.dataset, "dataset_b": B.dataset})
                    df.at[b, "status"] = "Possible match"
                    df.at[b, "group_id"] = A.record_id
                    df.at[b, "reason"] = f"Possible match to {A.record_id} (score {s:.0f}): " + ("; ".join(diffs) or "formatting differences") + ". Routed to staff review"
    pairs = pd.DataFrame(pairs, columns=["pair_id", "record_a", "record_b", "score", "why", "dataset_a", "dataset_b"])
    summary = df.status.value_counts().to_dict()
    return df.drop(columns=[c for c in df.columns if c.startswith("n_")]), pairs, summary
