#!/usr/bin/env python3
"""Paket 1: integrity audit for Aceh dasarian rainfall and climate indices.
Run from any directory within the project, or supply --root.
The raw workbook is never modified. No imputation or standardization.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
from datetime import datetime, timezone
import platform
import numpy as np
import pandas as pd

FILENAME = "Aceh_1_DataDasarian.xlsx"
SHEET = "DASARIAN"
START, END = 1991, 2024
DATE = "TanggalDasarian"
KEYS = ["Tahun", "Bulan", "Dasarian"]
INDICES = ["NINO_3.4", "DMI", "AUSMI", "WNPMI", "IMI"]
NUMERIC = KEYS + ["CH"] + INDICES
REQUIRED = [DATE, *NUMERIC]


def discover_root(explicit: str | None) -> Path:
    if explicit:
        root = Path(explicit).expanduser().resolve()
        if not (root / "DATA" / "RAW" / FILENAME).is_file():
            raise FileNotFoundError(f"Input workbook not found under {root / 'DATA' / 'RAW'}")
        return root
    seen = set()
    for seed in (Path(__file__).resolve().parent, Path.cwd()):
        for parent in (seed, *seed.parents):
            if parent in seen:
                continue
            seen.add(parent)
            if (parent / "DATA" / "RAW" / FILENAME).is_file():
                return parent
    raise FileNotFoundError(f"Cannot locate DATA/RAW/{FILENAME}. Use --root PROJECT_DIRECTORY.")


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def expected_dates() -> pd.DatetimeIndex:
    return pd.DatetimeIndex([pd.Timestamp(y,m,day)
                             for y in range(START, END+1)
                             for m in range(1,13) for day in (1,11,21)])


def audit(raw: pd.DataFrame):
    checks = []
    def check(name, passed, detail):
        checks.append({"check": name, "status": "PASS" if passed else "FAIL",
                       "detail": str(detail)})
    missing = [c for c in REQUIRED if c not in raw.columns]
    check("Required columns", not missing, f"Missing: {missing}")
    check("Row count", len(raw) == len(expected_dates()), f"{len(raw)} / {len(expected_dates())}")
    if missing:
        return None, checks
    d = raw[REQUIRED].copy()
    d[DATE] = pd.to_datetime(d[DATE], errors="coerce")
    check("Valid dates", d[DATE].notna().all(), f"Invalid: {int(d[DATE].isna().sum())}")
    for c in NUMERIC:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    bad = (~np.isfinite(d[NUMERIC].to_numpy(dtype=float))).sum(axis=0)
    check("Finite numeric values", not bad.any(), dict(zip(NUMERIC, map(int,bad))))
    duplicates = int(d[DATE].duplicated(keep=False).sum())
    check("Unique dates", duplicates == 0, f"Duplicate-date rows: {duplicates}")
    expected = expected_dates()
    observed = pd.DatetimeIndex(d[DATE].dropna().unique())
    missing_dates = expected.difference(observed)
    extras = observed.difference(expected)
    check("Exact 1991-2024 dasarian coverage", len(missing_dates)==0 and len(extras)==0,
          f"Missing: {len(missing_dates)}; unexpected: {len(extras)}; examples: "
          f"{[str(x.date()) for x in missing_dates[:5]]} / {[str(x) for x in extras[:5]]}")
    match = (d["Tahun"].eq(d[DATE].dt.year) & d["Bulan"].eq(d[DATE].dt.month))
    check("Year/month match date", match.all(), f"Mismatched: {int((~match).sum())}")
    dekad = (d[DATE].dt.month-1)*3 + (d[DATE].dt.day-1)//10 + 1
    match_d = d["Dasarian"].eq(dekad)
    check("Annual dasarian number (1-36)", match_d.all(), f"Mismatched: {int((~match_d).sum())}")
    check("Nonnegative rainfall", (d["CH"]>=0).all(), f"Negative: {int((d['CH']<0).sum())}")
    by_year = d.groupby("Tahun").size()
    check("36 observations each year", len(by_year)==34 and by_year.eq(36).all(),
          f"Years: {len(by_year)}; counts: {by_year.value_counts().to_dict()}")
    by_month = d.groupby(["Tahun","Bulan"]).size()
    check("3 observations each month", len(by_month)==408 and by_month.eq(3).all(),
          f"Year-months: {len(by_month)}; counts: {by_month.value_counts().to_dict()}")
    if any(c["status"]=="FAIL" for c in checks):
        return None, checks
    d[KEYS] = d[KEYS].astype(int)
    d = d.sort_values(DATE).reset_index(drop=True)
    month = d["Bulan"]
    d["DasarianDalamBulan"] = (d["Dasarian"]-1)%3+1
    d["DaysInDasarian"] = np.where(d["DasarianDalamBulan"]==3, d[DATE].dt.days_in_month-20, 10)
    d["Season"] = np.select([month.isin([1,10,11,12]),month.isin([3,4]),
                              month.isin([5,6,7,8,9]),month.eq(2)],
                             ["R1","R2","D1","D2"],default="")
    d["Year_OctSep_End"] = d["Tahun"] + month.ge(10).astype(int)
    d["Year_FebJan_Start"] = d["Tahun"] - month.eq(1).astype(int)
    return d, checks


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", help="Optional project root (default: discover automatically)")
    args = ap.parse_args()
    root = discover_root(args.root)
    raw_path = root/"DATA"/"RAW"/FILENAME
    log = root/"OUTPUT"/"LOGS"/"P01"
    tables = root/"OUTPUT"/"TABLES"/"P01"
    processed = root/"DATA"/"PROCESSED"
    for path in (log,tables,processed):
        path.mkdir(parents=True, exist_ok=True)
    source_hash = sha256(raw_path)
    # Ignore only wholly empty rows. Retain partially missing records for audit.
    raw = pd.read_excel(raw_path, sheet_name=SHEET, engine="openpyxl").dropna(how="all")
    d, checks = audit(raw)
    pd.DataFrame(checks).to_csv(tables/"P01_integrity_checks.csv",index=False,encoding="utf-8-sig")
    summary = {
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "input": str(raw_path.relative_to(root)), "sheet": SHEET, "sha256": source_hash,
        "python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
        "observations": len(raw), "checks": checks,
        "status": "PASS" if d is not None else "FAIL",
        "limitations": ["Source, units and definitions of climate indices still require metadata verification.",
                        "Raw rainfall CH is treated as an accumulated dasarian total per manuscript; confirm units.",
                        "No temporal aggregation of indices performed; weighting (equal dasarian versus day-weighted) remains a modeling choice.",
                        "Calendar R1 combines Jan and Oct-Dec of the same year, not a contiguous Oct-Jan season.",
                        "No imputation, standardization, model fitting or significance testing performed."]
    }
    print("\n=== PAKET 1 | DATA AUDIT ===")
    print(f"Project : {root}")
    print(f"Input   : {raw_path.relative_to(root)}")
    for c in checks:
        print(f"[{c['status']}] {c['check']}: {c['detail']}")
    if d is None:
        (log/"P01_audit_summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
        print("AUDIT FAILED. No new processed data written. Do not use any old processed outputs.")
        return 2
    annual = d.groupby("Tahun",sort=True)["CH"].sum().rename("Annual_CH_mm")
    calendar = d.pivot_table(index="Tahun",columns="Season",values="CH",aggfunc="sum").reindex(columns=["R1","R2","D1","D2"])
    residual = annual-calendar.sum(axis=1)
    cov = calendar.cov()
    share = cov.sum(axis=1)/cov.to_numpy().sum()*100
    rows = []
    for label, col in [("Calendar","Tahun"),("Oct-Sep (ending year)","Year_OctSep_End"),("Feb-Jan (starting year)","Year_FebJan_Start")]:
        counts = d.groupby(col).size()
        complete = counts[counts==36].index
        subset = d[d[col].isin(complete)]
        totals = subset.groupby(col)["CH"].sum()
        seasonal = subset.pivot_table(index=col,columns="Season",values="CH",aggfunc="sum").reindex(columns=["R1","R2","D1","D2"])
        diff = float((totals-seasonal.sum(axis=1)).abs().max())
        rows.append({"Basis":label,"First_year":int(complete.min()),"Last_year":int(complete.max()),"N":len(complete),
                     "Mean_mm":float(totals.mean()),"SD_mm":float(totals.std(ddof=1)),"Variance_mm2":float(totals.var(ddof=1)),
                     "Max_sum_residual_mm":diff})
    basis = pd.DataFrame(rows)
    summary["annual_mean_mm"] = float(annual.mean())
    summary["annual_sd_mm"] = float(annual.std(ddof=1))
    summary["annual_variance_mm2"] = float(annual.var(ddof=1))
    summary["max_calendar_sum_residual_mm"] = float(residual.abs().max())
    summary["calendar_seasonal_variance_share_pct"] = {k:float(v) for k,v in share.items()}
    summary["basis_summary"] = rows
    summary["input_hash_verified"] = (source_hash == sha256(raw_path))
    if not summary["input_hash_verified"] or (basis["Max_sum_residual_mm"]>1e-8).any():
        summary["status"]="FAIL"
        (log/"P01_audit_summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
        print("AUDIT FAILED: raw file changed or aggregation identity failed.")
        return 2
    d.to_csv(processed/"Aceh_Dasarian_Audited.csv",index=False,date_format="%Y-%m-%d",encoding="utf-8-sig")
    calendar.assign(Annual_CH_mm=annual,Sum_residual_mm=residual).to_csv(tables/"P01_calendar_season_totals.csv",encoding="utf-8-sig")
    basis.to_csv(tables/"P01_annual_basis_check.csv",index=False,encoding="utf-8-sig")
    d[["CH",*INDICES]].describe().T.to_csv(tables/"P01_variable_statistics.csv",encoding="utf-8-sig")
    (log/"P01_audit_summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
    print("\n--- Annual rainfall consistency ---")
    print(basis.to_string(index=False,float_format=lambda v:f"{v:.6f}"))
    print("\nCalendar variance shares (%):")
    print(share.to_string(float_format=lambda v:f"{v:.4f}"))
    print("\nAUDIT PASSED | Metadata still requires confirmation.")
    print("Processed: DATA/PROCESSED/Aceh_Dasarian_Audited.csv")
    print("Tables   : OUTPUT/TABLES/P01")
    print("Log      : OUTPUT/LOGS/P01/P01_audit_summary.json")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}",file=sys.stderr)
        sys.exit(2)
