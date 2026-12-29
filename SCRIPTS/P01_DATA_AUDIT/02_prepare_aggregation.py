#!/usr/bin/env python3
"""Paket 1: build consistent annual/seasonal/monthly targets and predictors.
Requires a successful 01_data_audit.py run. Does not fit models or standardize.
Run with python SCRIPTS/P01_DATA_AUDIT/02_prepare_aggregation.py.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

RAW = "Aceh_1_DataDasarian.xlsx"
AUDITED = "Aceh_Dasarian_Audited.csv"
INDICES = ["NINO_3.4", "DMI", "AUSMI", "WNPMI", "IMI"]
SEASONS = ["R1", "R2", "D1", "D2"]
COUNTS = {"R1": 12, "R2": 6, "D1": 15, "D2": 3}
BASES = {"Calendar": "Tahun", "OctSep_End": "Year_OctSep_End",
         "FebJan_Start": "Year_FebJan_Start"}
WEIGHTS = ["day_weighted", "equal_dasarian"]


def find_root(explicit):
    if explicit:
        roots = [Path(explicit).expanduser().resolve()]
    else:
        roots = []
        for seed in (Path(__file__).resolve().parent, Path.cwd()):
            roots.extend([seed, *seed.parents])
    for root in roots:
        if (root/"DATA"/"RAW"/RAW).is_file():
            return root
    raise FileNotFoundError(f"Project root not found (DATA/RAW/{RAW}). Supply --root.")


def hash_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_verified(root):
    raw_path = root/"DATA"/"RAW"/RAW
    clean_path = root/"DATA"/"PROCESSED"/AUDITED
    audit_path = root/"OUTPUT"/"LOGS"/"P01"/"P01_audit_summary.json"
    receipt = json.loads(audit_path.read_text(encoding="utf-8"))
    if receipt.get("status") != "PASS" or receipt.get("sha256") != hash_file(raw_path):
        raise ValueError("Raw dataset does not match a successful audit. Rerun script 01.")
    data = pd.read_csv(clean_path, parse_dates=["TanggalDasarian"]).sort_values("TanggalDasarian").reset_index(drop=True)
    original = pd.read_excel(raw_path, sheet_name="DASARIAN").dropna(how="all")
    original["TanggalDasarian"] = pd.to_datetime(original["TanggalDasarian"])
    original = original.sort_values("TanggalDasarian").reset_index(drop=True)
    if len(data)!=1224 or len(original)!=1224 or not data["TanggalDasarian"].equals(original["TanggalDasarian"]):
        raise ValueError("Audited dates/row count differ from source workbook. Rerun script 01.")
    cols = ["Tahun","Bulan","Dasarian","CH",*INDICES]
    if not np.allclose(data[cols].to_numpy(dtype=float), original[cols].to_numpy(dtype=float),
                       rtol=1e-12, atol=1e-12, equal_nan=False):
        raise ValueError("Audited numeric data differ from the raw workbook. Rerun script 01.")
    # Recompute calendar definitions from timestamps to avoid stale derived values.
    date = data["TanggalDasarian"]
    month = date.dt.month
    data["DaysInDasarian"] = np.where(date.dt.day.eq(21), date.dt.days_in_month-20, 10)
    data["Season"] = np.select([month.isin([1,10,11,12]),month.isin([3,4]),
                                  month.isin([5,6,7,8,9]),month.eq(2)],SEASONS,default="")
    data["Year_OctSep_End"] = date.dt.year + month.ge(10).astype(int)
    data["Year_FebJan_Start"] = date.dt.year - month.eq(1).astype(int)
    return data, raw_path, clean_path, audit_path


def agg(g, weighting):
    n = len(g)
    values = g[INDICES].to_numpy(dtype=float)
    w = g["DaysInDasarian"].to_numpy(dtype=float) if weighting == "day_weighted" else np.ones(n)
    res = {"Rainfall_mm": float(g["CH"].sum()), "N_Dasarian":n,
           "N_Days":int(g["DaysInDasarian"].sum()),
           "Start_date":g["TanggalDasarian"].min().strftime("%Y-%m-%d"),
           "End_date":(g["TanggalDasarian"]+pd.to_timedelta(g["DaysInDasarian"]-1,unit="D")).max().strftime("%Y-%m-%d")}
    res.update(zip(INDICES,np.average(values,axis=0,weights=w).tolist()))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", help="Optional project root")
    args = ap.parse_args()
    root = find_root(args.root)
    d, raw, clean, audit = load_verified(root)
    target_dir = root/"DATA"/"PROCESSED"
    tables = root/"OUTPUT"/"TABLES"/"P01"
    logs = root/"OUTPUT"/"LOGS"/"P01"
    for p in (target_dir,tables,logs):
        p.mkdir(parents=True,exist_ok=True)
    annual, seasonal, monthly, checks = [], [], [], []
    for basis, col in BASES.items():
        n = d.groupby(col).size()
        complete_years = n[n.eq(36)].index
        excluded_years = [int(y) for y in n[~n.eq(36)].index]
        for weighting in WEIGHTS:
            for year,g in d[d[col].isin(complete_years)].groupby(col,sort=True):
                h = {"Basis":basis,"Weighting":weighting,"Year":int(year)}
                a = agg(g,weighting)
                model_seasons = []
                for season in SEASONS:
                    q = g[g["Season"].eq(season)]
                    if len(q)!=COUNTS[season]:
                        raise ValueError(f"Incorrect seasonal size: {basis}, {year}, {season}")
                    s = agg(q,weighting)
                    seasonal.append({**h,"Season":season,**s})
                    model_seasons.append(s)
                total = sum(s["Rainfall_mm"] for s in model_seasons)
                residual = a["Rainfall_mm"]-total
                # Reconstruct annual predictor mean from seasonal weighted means.
                w = np.array([s["N_Days" if weighting=="day_weighted" else "N_Dasarian"] for s in model_seasons])
                x = np.array([[s[k] for k in INDICES] for s in model_seasons])
                err = float(np.max(np.abs(np.average(x,axis=0,weights=w)-np.array([a[k] for k in INDICES]))))
                if abs(residual)>1e-8 or err>1e-10:
                    raise ValueError(f"Aggregation identity failed: {basis}, {year}, {weighting}")
                annual.append({**h,**a})
                checks.append({**h,"Rainfall_sum_residual_mm":residual,
                               "Max_predictor_reconstruction_error":err,
                               "Excluded_incomplete_years":",".join(map(str,excluded_years))})
    for weighting in WEIGHTS:
        for (year,month),g in d.groupby(["Tahun","Bulan"],sort=True):
            if len(g)!=3:
                raise ValueError(f"Incomplete month {year}-{month}")
            monthly.append({"Weighting":weighting,"Year":int(year),"Month":int(month),**agg(g,weighting)})
    annual, seasonal, monthly, checks = map(pd.DataFrame,(annual,seasonal,monthly,checks))
    if len(annual)!=200 or len(seasonal)!=800 or len(monthly)!=816:
        raise ValueError(f"Unexpected output sizes: {len(annual)}, {len(seasonal)}, {len(monthly)}")
    # E2 and E3 use exactly the same D1 predictor values in each aggregation year.
    # Wide file intentionally retains both annual and per-season inputs separately.
    merge_keys = ["Basis","Weighting","Year"]
    wide = annual[merge_keys+["Rainfall_mm",*INDICES]].rename(
        columns={k:f"Annual_{k}" for k in ["Rainfall_mm",*INDICES]})
    for season in SEASONS:
        s = seasonal[seasonal["Season"].eq(season)][merge_keys+["Rainfall_mm",*INDICES]].rename(
            columns={k:f"{season}_{k}" for k in ["Rainfall_mm",*INDICES]})
        wide = wide.merge(s,on=merge_keys,validate="one_to_one")
    files = {}
    for name,frame in [("Aceh_Annual.csv",annual),("Aceh_Seasonal.csv",seasonal),
                       ("Aceh_Monthly.csv",monthly),("Aceh_E1_E4_Aligned.csv",wide)]:
        path = target_dir/name
        frame.to_csv(path,index=False,encoding="utf-8-sig")
        files[name] = {"rows":len(frame),"sha256":hash_file(path)}
    checks.to_csv(tables/"P01_aggregation_checks.csv",index=False,encoding="utf-8-sig")
    receipt = {"status":"PASS","run_utc":datetime.now(timezone.utc).isoformat(),
               "raw_sha256":hash_file(raw),"audited_sha256":hash_file(clean),
               "audit_summary_sha256":hash_file(audit),"outputs":files,
               "rainfall":"Sum of dasarian totals (assuming CH is mm per dasarian, consistent with manuscript).",
               "day_weighted":"Weighted by actual calendar days (10,10,8-11 as applicable); valid if index represents dasarian daily mean.",
               "equal_dasarian":"Arithmetic mean of dasarian index values; equivalent to averaging equal-weight monthly means when each month has exactly 3 values.",
               "calendar_R1":"January plus October-December of same calendar year, not contiguous.",
               "season_years":"OctSep_End and FebJan_Start preserve contiguous R1. Incomplete endpoints excluded.",
               "limits":"Metadata verification pending; no predictor standardization, interaction calculation, model fitting or forecasting."}
    (logs/"P01_aggregation_summary.json").write_text(json.dumps(receipt,indent=2),encoding="utf-8")
    print("\n=== PAKET 1 | TEMPORAL AGGREGATION ===")
    print(f"Project: {root}")
    print("\nNumber of aligned annual samples (per weighting):")
    print(annual.groupby(["Basis","Weighting"]).size().to_string())
    print("\nCalendar rainfall summaries (day-weighted indices):")
    a=annual[annual["Basis"].eq("Calendar")&annual["Weighting"].eq("day_weighted")]
    print(f"Annual mean: {a.Rainfall_mm.mean():.6f} mm; SD: {a.Rainfall_mm.std(ddof=1):.6f} mm")
    print(f"Max rainfall sum residual: {checks.Rainfall_sum_residual_mm.abs().max():.3e} mm")
    print(f"Max predictor reconstruction error: {checks.Max_predictor_reconstruction_error.max():.3e}")
    print("\nOutputs (both weighting schemes):")
    for name,v in files.items():
        print(f"  DATA/PROCESSED/{name}: {v['rows']} rows")
    print("\nAGGREGATION PASSED | No model fitted. Index metadata/weighting remains provisional.")
    return 0


if __name__=="__main__":
    try:
        sys.exit(main())
    except (OSError,ValueError,KeyError) as exc:
        print(f"ERROR: {exc}",file=sys.stderr)
        sys.exit(2)
