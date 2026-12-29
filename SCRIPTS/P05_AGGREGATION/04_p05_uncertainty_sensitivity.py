#!/usr/bin/env python3
"""P05 add-on: paired circular-block bootstrap, evaluation/training-window
sensitivity, and fixed exploratory E5 hybrid reconstructions.

Requires script 03 (same folder) and its verified outputs. No changes to these.
Bootstrap is conditional on the saved OOS predictions (no refitting).
"""
from __future__ import annotations
import argparse
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path
import sys
import numpy as np
import pandas as pd

SCRIPT03="03_run_aggregation_experiments.py"
SEASONS=["R1","R2","D1","D2"]
EXPS=["E1","E2","E3","E4","E5a","E5b"]


def module03():
    path=Path(__file__).resolve().with_name(SCRIPT03)
    spec=importlib.util.spec_from_file_location("p05_core",path)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"Script 03 required beside this script: {path}")
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def verify_files(m,root):
    log=root/"OUTPUT"/"LOGS"/"P05"/"P05_experiment_summary.json"
    receipt=json.loads(log.read_text(encoding="utf-8"))
    if receipt.get("status")!="PASS":
        raise ValueError("Script 03 did not pass.")
    # 04 depends on the recorded data and on the identical model settings.
    path=root/"DATA"/"PROCESSED"/m.DATA
    if m.sha256(path)!=receipt["input_sha256"]:
        raise ValueError("Input differs from script 03. Rerun script 03.")
    if receipt["alpha_grid"]!=m.ALPHAS or receipt["monsoon_candidates"]!=m.MONSOONS or receipt["inner_min_train"]!=m.MIN_INNER:
        raise ValueError("Core model settings have changed. Rerun script 03.")
    for name,info in receipt["outputs"].items():
        if m.sha256(root/"OUTPUT"/"TABLES"/"P05"/name)!=info["sha256"]:
            raise ValueError(f"P05 output changed: {name}; rerun script 03.")
    return receipt,pd.read_csv(path),pd.read_csv(root/"OUTPUT"/"TABLES"/"P05"/"P05_oos_predictions.csv"),pd.read_csv(root/"OUTPUT"/"TABLES"/"P05"/"P05_seasonal_components.csv")


def hybrid(pred,components):
    keys=["Basis","Weighting","Year"]
    out=[]
    for k,g in components.groupby(keys,sort=False):
        if len(g)!=4 or set(g.Season)!=set(SEASONS):
            raise ValueError(f"Missing E4 components for {k}")
        d=g.set_index("Season")
        e4=pred[(pred.Basis==k[0])&(pred.Weighting==k[1])&(pred.Year==k[2])&(pred.Experiment=="E4")]
        if len(e4)!=1:
            raise ValueError(f"Missing E4 prediction for {k}")
        ref=e4.iloc[0]
        for variant,base in [("E5a","Climatology"),("E5b","Persistence")]:
            r=ref.to_dict()
            prediction=float(d.loc["D1","Ridge"]+d.loc[["R1","R2","D2"],base].sum())
            r.update({"Experiment":variant,"Ridge":prediction,
                      "Predictor_Window":f"D1 Ridge + {base} (other seasons)",
                      "Monsoon":str(d.loc["D1","Monsoon"]),"Alpha":float(d.loc["D1","Alpha"]),
                      "Inner_RMSE":np.nan})
            out.append(r)
    return pd.DataFrame(out)


def circular_indices(n,block,reps,rng):
    # One vector of year indices shared across every model and reference in a
    # paired comparison. Circular wrapping avoids dropping endpoint years.
    starts=rng.integers(0,n,size=(reps,int(np.ceil(n/block))))
    return ((starts[:,:,None]+np.arange(block))%n).reshape(reps,-1)[:,:n]


def bootstrap(pred,args):
    rows=[]
    for (basis,weight),g in pred.groupby(["Basis","Weighting"],sort=False):
        p=g.pivot(index="Year",columns="Experiment",values=["Observed","Ridge","Climatology","Persistence"]).sort_index()
        if p.isna().any().any():
            raise ValueError("Unaligned years or missing predictions for bootstrap")
        years=p.index.to_numpy(int)
        if not np.all(np.diff(years)==1):
            raise ValueError("Bootstrap requires contiguous evaluation-year labels")
        for target,experiments in [("Annual",["E1","E2","E4","E5a","E5b"]),("D1",["E3"])]:
            ref=experiments[0]
            obs=p["Observed"][ref].to_numpy()
            cl=p["Climatology"][ref].to_numpy()
            per=p["Persistence"][ref].to_numpy()
            # Enforce identical all-year target and benchmark within the target group.
            for e in experiments:
                for col,arr in [("Observed",obs),("Climatology",cl),("Persistence",per)]:
                    if not np.allclose(p[col][e].to_numpy(),arr,atol=1e-8,rtol=0):
                        raise ValueError(f"{target} paired target/benchmark mismatch: {e}")
            errors={"Climatology":(cl-obs)**2,"Persistence":(per-obs)**2}
            errors.update({e:(p["Ridge"][e].to_numpy()-obs)**2 for e in experiments})
            pairs=[]
            for e in experiments:
                pairs.extend([("Climatology",e),("Persistence",e)])
            if target=="Annual":
                pairs.extend([("E1","E2"),("E1","E4"),("E2","E4"),
                              ("E4","E5a"),("E4","E5b")])
            points={k:float(np.sqrt(v.mean())) for k,v in errors.items()}
            for L in args.blocks:
                if L>len(years):
                    raise ValueError("Block length exceeds evaluation sample")
                # Same paired resampling across comparisons/configurations of equal length.
                rng=np.random.default_rng(args.seed+L)
                indices=circular_indices(len(years),L,args.reps,rng)
                rms={k:np.sqrt(v[indices].mean(axis=1)) for k,v in errors.items()}
                clim=rms["Climatology"]
                for baseline,model in pairs:
                    br=rms[baseline]; nr=rms[model]
                    delta=br-nr
                    skill_delta=np.divide(delta,clim,out=np.full_like(delta,np.nan),where=clim>0)
                    relative=np.divide(delta,br,out=np.full_like(delta,np.nan),where=br>0)*100
                    d0=points[baseline]-points[model]
                    lo,hi=np.quantile(delta,[.025,.975])
                    sl,sh=np.nanquantile(skill_delta,[.025,.975])
                    rl,rh=np.nanquantile(relative,[.025,.975])
                    rows.append({"Basis":basis,"Weighting":weight,"Target":target,
                                 "Baseline":baseline,"Model":model,"N_Test":len(years),
                                 "First_Test":int(years.min()),"Last_Test":int(years.max()),
                                 "Block_Length":L,"Replicates":args.reps,
                                 "RMSE_reduction_mm":d0,"RMSE_reduction_CI_lo_mm":lo,"RMSE_reduction_CI_hi_mm":hi,
                                 "RMSE_reduction_pct":100*d0/points[baseline],
                                 "Reduction_pct_CI_lo":rl,"Reduction_pct_CI_hi":rh,
                                 "Skill_difference":d0/points["Climatology"],
                                 "Skill_diff_CI_lo":sl,"Skill_diff_CI_hi":sh,
                                 "CI_excludes_zero":bool(lo>0 or hi<0)})
    return pd.DataFrame(rows)


def metrics_rows(m,pred,label,train_history=None):
    records=[]
    for keys,g in pred.groupby(["Basis","Weighting","Experiment"],sort=False):
        for item in m.metrics(g):
            records.append({"Sensitivity":label,"Training_History":train_history or "All available before test",
                            "Basis":keys[0],"Weighting":keys[1],"Experiment":keys[2],
                            "Target":g.Target.iloc[0],**item})
    return records


def fit_all(m,df,first,train_lower=None):
    pred=[]; comp=[]
    for basis in m.BASES:
        for w in m.WEIGHTINGS:
            g=df[(df.Basis==basis)&(df.Weighting==w)]
            if train_lower is not None:
                g=g[g.Year>=train_lower]
            p,c=m.run_config(g,basis,w,first)
            pred.extend(p);comp.extend(c)
    return pd.DataFrame(pred),pd.DataFrame(comp)


def compare_overlap(old,new):
    keys=["Basis","Weighting","Year","Experiment"]
    a=old.set_index(keys)
    b=new.set_index(keys).reindex(a.index)
    if b.Observed.isna().any():
        raise ValueError("Sensitivity run does not cover original OOS years")
    for col in ["Observed","Ridge","Climatology","Persistence"]:
        if not np.allclose(a[col],b[col],rtol=1e-9,atol=1e-6):
            raise ValueError(f"Core model overlap discrepancy in {col}. Verify script 03 and library versions.")


def main():
    pa=argparse.ArgumentParser(description=__doc__)
    pa.add_argument("--root",help="Optional project root")
    pa.add_argument("--reps",type=int,default=5000)
    pa.add_argument("--blocks",nargs="+",type=int,default=[1,2,3,4])
    pa.add_argument("--seed",type=int,default=20261229)
    args=pa.parse_args()
    if args.reps<1000 or not args.blocks or min(args.blocks)<1:
        raise ValueError("Use >=1000 replicates and positive block lengths")
    m=module03()
    root=m.discover_root(args.root)
    receipt,df,original,components=verify_files(m,root)
    print("\n=== PAKET 5 | UNCERTAINTY & SENSITIVITY ===")
    print(f"Project: {root}")
    print("E5a: D1 Ridge + climatology for R1/R2/D2")
    print("E5b: D1 Ridge + persistence for R1/R2/D2")
    print("E5a/E5b are fixed exploratory variants, not selected by test scores.")
    hybrids=hybrid(original,components)
    allpred=pd.concat([original,hybrids],ignore_index=True)
    ci=bootstrap(allpred,args)
    print(f"[PASS] Paired bootstrap: {len(ci)} rows; B={args.reps}; blocks={args.blocks}",flush=True)
    # Earliest start is 2004 (12+ prior calendar/season-year samples).
    # Refit earlier years once and subset output. Later start dates do not
    # change the overlapping predictions because their training histories match.
    earliest=min(2004,int(receipt["first_test_year"]))
    early,ec=fit_all(m,df,earliest)
    compare_overlap(original,early)
    early=pd.concat([early,hybrid(early,ec)],ignore_index=True)
    milestones=sorted(set([earliest,int(receipt["first_test_year"]),2010,2014]))
    history=[]
    for start in milestones:
        q=early[(early.Year>=start)&(early.Year<=2023)]
        history.extend(metrics_rows(m,q,f"Evaluation_years_{start}_2023"))
    print("[PASS] Evaluation-window sensitivity; common end 2023; original OOS overlap verified.",flush=True)
    # Separate actual training-history sensitivity, on 2010-2023 labels.
    # The all-available case is the original expanding history; 1996 limits training.
    primary=early[(early.Year>=2010)&(early.Year<=2023)]
    history.extend(metrics_rows(m,primary,"Training_history_2010_2023","All available"))
    limited,lc=fit_all(m,df,2010,train_lower=1996)
    limited=pd.concat([limited,hybrid(limited,lc)],ignore_index=True)
    history.extend(metrics_rows(m,limited[limited.Year<=2023],"Training_history_2010_2023","Start 1996"))
    print("[PASS] Alternative training history starting 1996; same test labels 2010-2023.",flush=True)
    sensitivity=pd.DataFrame(history)
    e5_metrics=pd.DataFrame(metrics_rows(m,allpred,"Original available test window"))
    out=root/"OUTPUT"/"TABLES"/"P05"/"ADDITIONAL"
    log=root/"OUTPUT"/"LOGS"/"P05"
    out.mkdir(parents=True,exist_ok=True)
    outputs={"P05_paired_block_bootstrap.csv":ci,
             "P05_window_sensitivity.csv":sensitivity,
             "P05_E5_predictions.csv":hybrids,
             "P05_E1_E5_performance.csv":e5_metrics}
    hashes={}
    for name,frame in outputs.items():
        path=out/name; frame.to_csv(path,index=False,encoding="utf-8-sig")
        hashes[name]={"rows":len(frame),"sha256":m.sha256(path)}
    report={"status":"PASS","run_utc":datetime.now(timezone.utc).isoformat(),
            "source_03_input_sha256":receipt["input_sha256"],"reps":args.reps,
            "blocks":args.blocks,"seed":args.seed,"outputs":hashes,
            "bootstrap":"Paired circular moving-block resampling of fixed OOS years/errors. Percentile 95% intervals; block 1 is IID.",
            "interpretation":"Conditional uncertainty of evaluated OOS score differences, not full model-refitting uncertainty or causal inference. Short series, overlapping training and multiple comparisons limit inference.",
            "evaluation_window":"2004, 2006, 2010 and 2014 starts (plus original start if different); labels end 2023. Comparisons isolate test-period composition because shared years have identical predictions.",
            "training_history":"All available vs training start 1996; common test labels 2010-2023. Both tuned within train only.",
            "E5a":"D1 uses E3 Ridge; other seasonal predictions use training climatology.",
            "E5b":"D1 uses E3 Ridge; other seasonal predictions use previous season-year persistence.",
            "E5_status":"Exploratory post hoc model definitions; report both; no claim of independent confirmatory superiority.",
            "scope":"Same-window climate predictors are retrospective; no operational lead-time claim."}
    (log/"P05_additional_summary.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("\n--- Calendar / equal_dasarian | original window ---")
    show=e5_metrics[(e5_metrics.Basis=="Calendar")&(e5_metrics.Weighting=="equal_dasarian")&
                    (e5_metrics.Model=="Ridge")]
    print(show[["Experiment","N_Test","RMSE_mm","RMSE_Skill"]].to_string(index=False,float_format=lambda x:f"{x:.4f}"))
    L=3 if 3 in args.blocks else args.blocks[0]
    bs=ci[(ci.Basis=="Calendar")&(ci.Weighting=="equal_dasarian")&(ci.Block_Length==L)]
    subset=bs[((bs.Baseline=="E1")&bs.Model.isin(["E2","E4"]))|
              ((bs.Baseline=="Climatology")&bs.Model.isin(["E3","E5a","E5b"]))|
              ((bs.Baseline=="Persistence")&bs.Model.isin(["E5a","E5b"]))]
    print(f"\nPaired 95% CI, block length {L}; positive = RMSE reduction:")
    print(subset[["Baseline","Model","RMSE_reduction_mm","RMSE_reduction_CI_lo_mm","RMSE_reduction_CI_hi_mm"]].to_string(index=False,float_format=lambda x:f"{x:.3f}"))
    print("\nP05 ADDITIONAL ANALYSES PASSED | OUTPUT/TABLES/P05/ADDITIONAL")
    return 0


if __name__=="__main__":
    try: sys.exit(main())
    except (OSError,ValueError,KeyError,np.linalg.LinAlgError) as exc:
        print(f"ERROR: {exc}",file=sys.stderr);sys.exit(2)
