#!/usr/bin/env python3
"""Paket 5: E1-E4 controlled, rolling-origin, out-of-sample experiments.
Contemporaneous indices: retrospective conditional estimates, NOT advance forecasts.
No data leakage from standardization, monsoon selection, or Ridge tuning.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import numpy as np
import pandas as pd

DATA = "Aceh_E1_E4_Aligned.csv"
MONSOONS = ["AUSMI", "IMI", "WNPMI"]
SEASONS = ["R1", "R2", "D1", "D2"]
BASES = ["Calendar", "OctSep_End", "FebJan_Start"]
WEIGHTINGS = ["equal_dasarian", "day_weighted"]
ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
MIN_INNER = 10
EXPERIMENTS = {"E1":("Annual","Annual"),"E2":("Annual","D1"),
               "E3":("D1","D1"),"R1":("R1","R1"),"R2":("R2","R2"),"D2":("D2","D2")}


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def discover_root(explicit):
    if explicit:
        roots=[Path(explicit).expanduser().resolve()]
    else:
        roots=[]
        for start in (Path(__file__).resolve().parent,Path.cwd()):
            roots.extend([start,*start.parents])
    for root in roots:
        if (root/"DATA"/"PROCESSED"/DATA).is_file():
            return root
    raise FileNotFoundError(f"Cannot locate DATA/PROCESSED/{DATA}. Run script 02 first or use --root.")


def predictors(df, prefix, monsoon):
    n=df[f"{prefix}_NINO_3.4"].to_numpy(float)
    d=df[f"{prefix}_DMI"].to_numpy(float)
    m=df[f"{prefix}_{monsoon}"].to_numpy(float)
    return np.column_stack((n,d,m,n*d))


def ridge_predictions(x,y,test,alphas):
    """Fit train-only centering/scaling; conventional penalty alpha*sum(beta**2).
    Intercept unpenalized. A constant predictor is scaled by 1 (zero anomaly).
    """
    mu=x.mean(0)
    sd=x.std(0,ddof=0)
    sd=np.where(sd>1e-12,sd,1.0)
    z=(x-mu)/sd
    z_test=(test-mu)/sd
    ymu=y.mean()
    lhs=z.T@z
    rhs=z.T@(y-ymu)
    return np.array([ymu+z_test@np.linalg.solve(lhs+a*np.eye(z.shape[1]),rhs) for a in alphas])


def tune(x_by_monsoon,y_train):
    """One-step inner expanding validation. Only outer training data reach here."""
    candidates=[]
    for monsoon,x in x_by_monsoon.items():
        errors=[]
        for j in range(MIN_INNER,len(y_train)):
            pred=ridge_predictions(x[:j],y_train[:j],x[j],ALPHAS)
            errors.append((pred-y_train[j])**2)
        mses=np.mean(np.vstack(errors),axis=0)
        for a,mse in zip(ALPHAS,mses):
            candidates.append((float(mse),monsoon,float(a)))
    mse,monsoon,alpha=min(candidates,key=lambda r:(r[0],r[1],r[2]))
    return monsoon,alpha,float(np.sqrt(mse))


def run_config(df,basis,weighting,first_test_year):
    df=df.sort_values("Year").reset_index(drop=True)
    years=df.Year.to_numpy(int)
    if not np.all(np.diff(years)==1):
        raise ValueError(f"Nonconsecutive year labels: {basis}/{weighting}")
    annual=df["Annual_Rainfall_mm"].to_numpy(float)
    summed=df[[f"{s}_Rainfall_mm" for s in SEASONS]].sum(axis=1).to_numpy(float)
    if not np.allclose(annual,summed,rtol=0,atol=1e-8):
        raise ValueError("Annual rainfall != sum of seasons")
    ys={exp:df[f"{target}_Rainfall_mm"].to_numpy(float) for exp,(target,_) in EXPERIMENTS.items()}
    xs={prefix:{m:predictors(df,prefix,m) for m in MONSOONS} for prefix in ("Annual",*SEASONS)}
    rows=[]; component_rows=[]
    for i,year in enumerate(years):
        if year<first_test_year:
            continue
        if i<=MIN_INNER:
            raise ValueError(f"Insufficient training data in {year}; choose later --first-test-year.")
        fold={}
        base={"Basis":basis,"Weighting":weighting,"Year":int(year),
              "Train_First":int(years[0]),"Train_Last":int(years[i-1]),"N_Train":i}
        for exp,(target,prefix) in EXPERIMENTS.items():
            y=ys[exp]
            m,a,inner=tune({k:v[:i] for k,v in xs[prefix].items()},y[:i])
            pred=float(ridge_predictions(xs[prefix][m][:i],y[:i],xs[prefix][m][i],[a])[0])
            rec={**base,"Experiment":exp,"Target":target,"Predictor_Window":prefix,
                 "Observed":float(y[i]),"Ridge":pred,"Climatology":float(y[:i].mean()),
                 "Persistence":float(y[i-1]),"Monsoon":m,"Alpha":a,"Inner_RMSE":inner}
            fold[exp]=rec
            if exp in ("E1","E2","E3"):
                rows.append(rec)
        parts=[fold[k] for k in ("R1","R2","E3","D2")]
        e4={**base,"Experiment":"E4","Target":"Annual","Predictor_Window":"Season-specific",
            "Observed":float(annual[i]),
            **{model:sum(r[model] for r in parts) for model in ("Ridge","Climatology","Persistence")},
            "Monsoon":"Season-specific","Alpha":np.nan,"Inner_RMSE":np.nan}
        if abs(e4["Observed"]-sum(r["Observed"] for r in parts))>1e-8:
            raise ValueError("E4 target mismatch")
        for k in ("Climatology","Persistence"):
            if abs(e4[k]-fold["E1"][k])>1e-8:
                raise ValueError(f"E4 {k} benchmark differs from E1; annual samples not aligned")
        rows.append(e4)
        for season,rec in zip(SEASONS,parts):
            component_rows.append({**rec,"Experiment":"E4_"+season,"Season":season})
    return rows,component_rows


def metrics(group):
    obs=group.Observed.to_numpy(float)
    cl_rmse=np.sqrt(np.mean((obs-group.Climatology.to_numpy(float))**2))
    sst=np.sum((obs-obs.mean())**2)
    ret=[]
    for model in ("Climatology","Persistence","Ridge"):
        err=group[model].to_numpy(float)-obs
        mse=float(np.mean(err**2)); rmse=float(np.sqrt(mse))
        ret.append({"Model":model,"N_Test":len(obs),"First_Test":int(group.Year.min()),
                    "Last_Test":int(group.Year.max()),"MSE_mm2":mse,"RMSE_mm":rmse,
                    "MAE_mm":float(np.mean(np.abs(err))),"Bias_mm":float(err.mean()),
                    "R2_OOS":float(1-np.sum(err**2)/sst) if sst>0 else np.nan,
                    "RMSE_Skill":float(1-rmse/cl_rmse) if cl_rmse>0 else np.nan,
                    "MSE_Skill":float(1-mse/cl_rmse**2) if cl_rmse>0 else np.nan})
    return ret


def metric_table(pred,comp,common_end):
    records=[]
    for window,end in [("Available",None),("Common_end",common_end)]:
        for source in (pred,comp):
            ds=source if end is None else source[source.Year.le(end)]
            for keys,g in ds.groupby(["Basis","Weighting","Experiment"],sort=False):
                for m in metrics(g):
                    records.append({"Evaluation_Window":window,"Basis":keys[0],"Weighting":keys[1],
                                    "Experiment":keys[2],"Target":g.Target.iloc[0],**m})
    return pd.DataFrame(records)


def comparisons(met):
    records=[]
    use=met[(met.Model=="Ridge")&met.Experiment.isin(["E1","E2","E4"])]
    for keys,g in use.groupby(["Evaluation_Window","Basis","Weighting"],sort=False):
        a=g.set_index("Experiment")
        for base,new in (("E1","E2"),("E1","E4"),("E2","E4")):
            b=a.loc[base]; n=a.loc[new]
            if b.N_Test!=n.N_Test or b.First_Test!=n.First_Test or b.Last_Test!=n.Last_Test:
                raise ValueError("Mismatched annual evaluation windows")
            records.append({"Evaluation_Window":keys[0],"Basis":keys[1],"Weighting":keys[2],
                            "Comparison":f"{new} vs {base}","N_Test":int(b.N_Test),
                            "RMSE_base_mm":b.RMSE_mm,"RMSE_new_mm":n.RMSE_mm,
                            "RMSE_reduction_mm":b.RMSE_mm-n.RMSE_mm,
                            "RMSE_reduction_pct":100*(1-n.RMSE_mm/b.RMSE_mm) if b.RMSE_mm else np.nan,
                            "Skill_difference":n.RMSE_Skill-b.RMSE_Skill})
    return pd.DataFrame(records)


def error_decomposition(components,pred):
    # E[e_i e_j] includes bias as well as covariance. Exact MSE closure.
    matrices=[]; shares=[]
    for (basis,weighting),g in components.groupby(["Basis","Weighting"],sort=False):
        e4=pred[(pred.Basis==basis)&(pred.Weighting==weighting)&(pred.Experiment=="E4")].set_index("Year")
        for model in ("Ridge","Climatology","Persistence"):
            errors=g.assign(Error=g[model]-g.Observed).pivot(index="Year",columns="Season",values="Error").reindex(columns=SEASONS)
            arr=errors.to_numpy(float)
            total=arr.sum(axis=1)
            if not np.allclose(total,(e4[model]-e4.Observed).reindex(errors.index),rtol=0,atol=1e-8):
                raise ValueError("Seasonal error total does not match annual E4")
            cross=arr.T@arr/len(arr)
            centered=arr-arr.mean(axis=0)
            cov=centered.T@centered/len(arr)
            mse=float(np.mean(total**2))
            if not np.isclose(cross.sum(),mse,rtol=1e-10,atol=1e-8):
                raise ValueError("MSE budget does not close")
            for i,s in enumerate(SEASONS):
                for j,t in enumerate(SEASONS):
                    matrices.append({"Basis":basis,"Weighting":weighting,"Model":model,
                                     "Season_i":s,"Season_j":t,"Mean_error_product_mm2":cross[i,j],
                                     "Centered_error_covariance_mm2":cov[i,j],
                                     "Bias_product_mm2":arr.mean(0)[i]*arr.mean(0)[j]})
                shares.append({"Basis":basis,"Weighting":weighting,"Model":model,"Season":s,
                               "N_Test":len(arr),"Own_MSE_mm2":cross[i,i],
                               "Net_cross_term_mm2":cross[i].sum()-cross[i,i],
                               "Allocated_annual_MSE_mm2":cross[i].sum(),"Annual_MSE_mm2":mse,
                               "Allocated_share_pct":100*cross[i].sum()/mse if mse>0 else np.nan})
    return pd.DataFrame(matrices),pd.DataFrame(shares)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",help="Project root (optional)")
    ap.add_argument("--first-test-year",type=int,default=2006,
                    help="First label evaluated; default 2006, 14+ prior years for all bases")
    args=ap.parse_args()
    root=discover_root(args.root)
    data_path=root/"DATA"/"PROCESSED"/DATA
    manifest_path=root/"OUTPUT"/"LOGS"/"P01"/"P01_aggregation_summary.json"
    manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status")!="PASS" or manifest["outputs"][DATA]["sha256"]!=sha256(data_path):
        raise ValueError("Aligned dataset does not match script 02 manifest. Rerun 02.")
    df=pd.read_csv(data_path)
    if df.duplicated(["Basis","Weighting","Year"]).any() or df.isna().any().any():
        raise ValueError("Missing values or duplicate year/basis/weighting rows")
    first=args.first_test_year
    common_end=int(df.groupby("Basis").Year.max().min())
    if first>=common_end:
        raise ValueError("Choose first test year earlier than common end.")
    pred=[]; comp=[]
    print("\n=== PAKET 5 | E1-E4 ROLLING-ORIGIN EXPERIMENTS ===")
    print(f"Project: {root}\nFirst test year: {first}, common-end sensitivity: {common_end}")
    print("Contemporaneous indices | Nested tuning per fold | No operational lead-time claim")
    for basis in BASES:
        for weighting in WEIGHTINGS:
            x=df[(df.Basis==basis)&(df.Weighting==weighting)]
            if x.empty: raise ValueError(f"Missing configuration: {basis}/{weighting}")
            p,c=run_config(x,basis,weighting,first)
            pred.extend(p); comp.extend(c)
            print(f"[PASS] {basis:13} {weighting:15} | {len(p)//4} test years",flush=True)
    pred=pd.DataFrame(pred)
    comp=pd.DataFrame(comp)
    # E3 is exactly the D1 model used by E4, not a separately tuned duplicate.
    es=pred[pred.Experiment.eq("E3")].set_index(["Basis","Weighting","Year"]).Ridge
    cs=comp[comp.Season.eq("D1")].set_index(["Basis","Weighting","Year"]).Ridge
    if not np.allclose(es,cs.reindex(es.index),rtol=0,atol=1e-12): raise ValueError("E3/E4 D1 mismatch")
    met=metric_table(pred,comp,common_end)
    compare=comparisons(met)
    mat,share=error_decomposition(comp,pred)
    out=root/"OUTPUT"/"TABLES"/"P05"
    logs=root/"OUTPUT"/"LOGS"/"P05"
    for p in (out,logs): p.mkdir(parents=True,exist_ok=True)
    frames={"P05_oos_predictions.csv":pred,"P05_seasonal_components.csv":comp,
            "P05_performance.csv":met,"P05_annual_comparisons.csv":compare,
            "P05_error_product_matrices.csv":mat,"P05_annual_MSE_budget.csv":share}
    output_hashes={}
    for name,frame in frames.items():
        path=out/name
        frame.to_csv(path,index=False,encoding="utf-8-sig")
        output_hashes[name]={"rows":len(frame),"sha256":sha256(path)}
    summary={"status":"PASS","run_utc":datetime.now(timezone.utc).isoformat(),
             "input_sha256":sha256(data_path),"python":platform.python_version(),"numpy":np.__version__,
             "first_test_year":first,"common_end":common_end,"inner_min_train":MIN_INNER,
             "alpha_grid":ALPHAS,"monsoon_candidates":MONSOONS,
             "interaction":"Product of raw NINO_3.4 and DMI window means, subsequently standardized with train-only means and population SD.",
             "model":"Same teleconnection-only Ridge structure for E1/E2/E3 and all E4 seasons. Unpenalized intercept.",
             "validation":"Outer expanding window. Inner expanding one-step CV on outer training data only; choose monsoon/alpha by minimum pooled inner RMSE. Deterministic ties by name and alpha.",
             "benchmark":"Training mean climatology; previous aggregation-year observation persistence. E1/E2/E4 share annual targets and benchmarks.",
             "primary_working_config":"Calendar / equal_dasarian / Available. Weighting remains provisional pending source metadata.",
             "limitations":["Contemporaneous indices; retrospective conditional prediction, not pre-season forecasting.",
                            "Original training split, fixed Ridge penalty, and monsoon choice not fully documented; a transparent reanalysis, not asserted exact reproduction of manuscript Table 6.",
                            "2006 is a pre-specified working test start ensuring >=14 training years for all bases; available periods end 2024 or 2023 depending on annual boundary.",
                            "Different annual boundaries describe different physical year windows, even at common labels.",
                            "No significance or causal interpretation from score differences alone."],
             "outputs":output_hashes}
    (logs/"P05_experiment_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    main=met[(met.Basis=="Calendar")&(met.Weighting=="equal_dasarian")&
             (met.Evaluation_Window=="Available")&met.Experiment.isin(["E1","E2","E3","E4"])]
    print("\n--- Primary working config: Calendar, equal_dasarian ---")
    print(main[["Experiment","Model","N_Test","RMSE_mm","MAE_mm","R2_OOS","RMSE_Skill"]].to_string(index=False,float_format=lambda x:f"{x:.4f}"))
    print("\nAnnual model comparison (positive RMSE reduction = improvement):")
    print(compare[(compare.Basis=="Calendar")&(compare.Weighting=="equal_dasarian")&(compare.Evaluation_Window=="Available")][
        ["Comparison","RMSE_reduction_mm","RMSE_reduction_pct","Skill_difference"]].to_string(index=False,float_format=lambda x:f"{x:.4f}"))
    print("\nP05 EXPERIMENTS PASSED | Outputs: OUTPUT/TABLES/P05 and OUTPUT/LOGS/P05")
    return 0


if __name__=="__main__":
    try: sys.exit(main())
    except (OSError,ValueError,KeyError,np.linalg.LinAlgError) as exc:
        print(f"ERROR: {exc}",file=sys.stderr); sys.exit(2)
