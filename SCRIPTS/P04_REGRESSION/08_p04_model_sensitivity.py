#!/usr/bin/env python3
"""P04 step 08: interaction and WNPMI sensitivity, in-sample and OOS.
Use same project as P01/P04/P05. Requires scripts 06, 07 and completed P05 03.
No additional packages beyond numpy, pandas, scipy.
Run: python SCRIPTS/P04_REGRESSION/08_p04_model_sensitivity.py
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy import stats

# Factorial fixed-index designs: W = WNPMI added; I = raw ENSO*IOD interaction.
FIXED={"F00":(False,False),"F01":(False,True),"F10":(True,False),"F11":(True,True)}
# Candidate family: A = all 3 candidates; R = AUSMI and IMI restricted.
CAND={"R0":(False,False),"R1":(False,True),"A0":(True,False),"A1":(True,True)}
# A1 exactly matches P05's single-monsoon candidate-selection rule.
CONTRASTS=[("F00","F01","Interaction_without_WNPMI"),("F10","F11","Interaction_with_WNPMI"),
           ("F00","F10","WNPMI_without_interaction"),("F01","F11","WNPMI_with_interaction"),
           ("R0","R1","Interaction_restricted_candidates"),("A0","A1","Interaction_all_candidates"),
           ("R0","A0","Allow_WNPMI_without_interaction"),("R1","A1","Allow_WNPMI_with_interaction")]
SEASONS=["R1","R2","D1","D2"]
TARGETS={"E1":("Annual","Annual"),"E2":("Annual","D1"),"E3":("D1","D1"),
         "R1":("R1","R1"),"R2":("R2","R2"),"D2":("D2","D2")}
INDICES=["NINO_3.4","DMI","AUSMI","IMI","WNPMI"]
INTER="NINO3.4_x_DMI"
SEASON_EXP=["R1","R2","E3","D2"]

def module(path,name):
    if not path.is_file(): raise FileNotFoundError(path)
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def verify_log(m,root,path,folder):
    a=json.loads(path.read_text(encoding="utf-8"))
    if a.get("status")!="PASS":raise ValueError(f"Unsuccessful prerequisite: {path.name}")
    for name,meta in a["outputs"].items():
        if m.sha(folder/name)!=meta["sha256"]:
            raise ValueError(f"Prerequisite output changed: {name}. Rerun appropriate script.")
    return a

def columns(g,window,indices,interaction):
    raw=g[[f"{window}_{i}" for i in indices]].to_numpy(float)
    names=list(indices)
    if interaction:
        raw=np.column_stack((raw,raw[:,0]*raw[:,1]));names.append(INTER)
    return raw,names

def insample(m,g,base,target,window):
    raw_y=g[f"{target}_Rainfall_mm"].to_numpy(float)
    y=m.zscore(raw_y);fits={};coeff=[];models=[];tests=[];effects=[]
    # Fixed four/five-index specifications plus all fixed single monsoon options.
    # No in-sample winner selection; every candidate is reported.
    specs={key:(INDICES if wn else INDICES[:4],inter) for key,(wn,inter) in FIXED.items()}
    for mon in INDICES[2:]:
        for inter in (False,True):
            specs[f"S_{mon}_{int(inter)}"]=(["NINO_3.4","DMI",mon],inter)
    for key,(indices,inter) in specs.items():
        x,names=columns(g,window,indices,inter)
        z=m.zscore(x);a=m.fit(y,z);fits[key]=a
        vif=np.diag(np.linalg.inv(z.T@z))*(len(y)-1)
        models.append({**base,"Specification":key,"Predictor_Count":len(names),
                       **{k:a[k] for k in ["R2","Adj_R2","AIC","BIC","Model_F","Model_p","DF","RSS"]}})
        for j,name in enumerate(names):
            for method,q in a["Tests"].items():
                coeff.append({**base,"Specification":key,"Index":name,"Method":method,
                              "Beta":a["Beta"][j+1],"VIF":vif[j],
                              **{k:q[k][j+1] for k in ("SE","t","p","CI_low","CI_high")}})
        if inter:
            # Conditional slope in mm per one SD of the focal index. A product
            # of raw window means is standardized as a feature. Main beta alone
            # is the slope at partner index = zero in original units.
            sx=x.std(axis=0,ddof=1);mu=x.mean(axis=0);sy=raw_y.std(ddof=1)
            b=a["Beta"]
            for j,partner in [(0,1),(1,0)]:
                for level in (-1,0,1):
                    pval=mu[partner]+level*sx[partner]
                    slope=sy*(b[j+1]+b[-1]*sx[j]*pval/sx[-1])
                    effects.append({**base,"Specification":key,"Focal_Index":names[j],
                                    "Partner_Index":names[partner],"Partner_SD_from_mean":level,
                                    "Partner_Value":pval,"Conditional_slope_mm_per_focal_SD":slope})
    comparisons=CONTRASTS[:4]+[(f"S_{mon}_0",f"S_{mon}_1",f"Interaction_{mon}") for mon in INDICES[2:]]
    for old,new,label in comparisons:
        a,b=fits[old],fits[new]
        f=(a["RSS"]-b["RSS"])/(b["RSS"]/b["DF"])
        if f< -1e-9:raise ValueError("Nested OLS RSS is inconsistent.")
        f=max(f,0)
        added="WNPMI" if label.startswith("WNPMI") else INTER
        names=columns(g,window,*specs[new])[1]
        j=names.index(added)+1
        if not np.isclose(f,b["Tests"]["OLS"]["t"][j]**2,atol=1e-9,rtol=1e-9):
            raise ValueError("Nested F/t squared inconsistent.")
        tests.append({**base,"Reference":old,"Alternative":new,"Contrast":label,"Added_Feature":added,
                      "Delta_R2":b["R2"]-a["R2"],"Delta_Adj_R2":b["Adj_R2"]-a["Adj_R2"],
                      "Partial_R2":(a["RSS"]-b["RSS"])/a["RSS"],"Delta_AIC":b["AIC"]-a["AIC"],
                      "Delta_BIC":b["BIC"]-a["BIC"],"Nested_F":f,"Nested_p":stats.f.sf(f,1,b["DF"]),
                      **{f"Added_p_{method}":q["p"][j] for method,q in b["Tests"].items()}})
    return coeff,models,tests,effects,fits["F10"]

def ridge_candidates(g,window):
    options={}
    for key,(wn,inter) in FIXED.items():
        options[key]={"Fixed":columns(g,window,INDICES if wn else INDICES[:4],inter)[0]}
    for key,(wn,inter) in CAND.items():
        mons=INDICES[2:] if wn else INDICES[2:4]
        options[key]={mon:columns(g,window,["NINO_3.4","DMI",mon],inter)[0] for mon in mons}
    return options

def oos(p05,g,base,target,window,first):
    y=g[f"{target}_Rainfall_mm"].to_numpy(float);years=g.Year.to_numpy(int)
    options=ridge_candidates(g,window)
    # Cache each inner-origin prediction once, always fit only preceding years.
    # Then outer tuning scores use only cached predictions for j < i.
    rows=[]
    for key,candidates in options.items():
        predictions={}
        for name,x in candidates.items():
            p=np.full((len(y),len(p05.ALPHAS)),np.nan)
            for j in range(p05.MIN_INNER,len(y)):
                p[j]=p05.ridge_predictions(x[:j],y[:j],x[j],p05.ALPHAS)
            predictions[name]=p
        for i,year in enumerate(years):
            if year<first:continue
            if i<=p05.MIN_INNER:raise ValueError("Too little inner training data")
            records=[]
            for name,p in predictions.items():
                mse=np.mean((p[p05.MIN_INNER:i]-y[p05.MIN_INNER:i,None])**2,axis=0)
                for a,j in zip(p05.ALPHAS,range(len(p05.ALPHAS))):
                    records.append((float(mse[j]),name,float(a),j))
            mse,name,a,j=min(records,key=lambda r:(r[0],r[1],r[2]))
            rows.append({**base,"Year":year,"Train_First":years[0],"Train_Last":years[i-1],
                         "N_Train":i,"Specification":key,"Monsoon":name,"Alpha":a,
                         "Inner_RMSE":np.sqrt(mse),"Observed":y[i],"Ridge":predictions[name][i,j],
                         "Climatology":y[:i].mean(),"Persistence":y[i-1]})
    return rows

def add_e4(pred):
    p=pred[pred.Experiment.isin(SEASON_EXP)]
    keys=["Basis","Weighting","Specification","Year"]
    rows=[]
    for group,r in p.groupby(keys,sort=False):
        if len(r)!=4 or set(r.Experiment)!=set(SEASON_EXP):raise ValueError("E4 missing seasonal estimates.")
        a=r.iloc[0];rec=dict(zip(keys,group))
        for name in ["Train_First","Train_Last","N_Train"]:
            if r[name].nunique()!=1:raise ValueError("E4 fold mismatch")
            rec[name]=a[name]
        rows.append({**rec,"Experiment":"E4","Target":"Annual","Predictor_Window":"Season-specific",
                     "Monsoon":"Season-specific","Alpha":np.nan,"Inner_RMSE":np.nan,
                     **{v:r[v].sum() for v in ("Observed","Ridge","Climatology","Persistence")}})
    return pd.concat([pred,pd.DataFrame(rows)],ignore_index=True)

def verify_p05(pred,root):
    p=root/"OUTPUT"/"TABLES"/"P05"
    original=pd.read_csv(p/"P05_oos_predictions.csv")
    parts=pd.read_csv(p/"P05_seasonal_components.csv")
    parts=parts[parts.Season.isin(["R1","R2","D2"])].copy();parts["Experiment"]=parts.Season
    orig=pd.concat([original,parts],ignore_index=True)
    keys=["Basis","Weighting","Experiment","Year"]
    a=pred[pred.Specification=="A1"].set_index(keys).sort_index()
    b=orig.set_index(keys).sort_index()
    if not a.index.equals(b.index):raise ValueError("A1 and P05 year/experiment mismatch.")
    for col in ("Observed","Ridge","Climatology","Persistence"):
        if not np.allclose(a[col],b[col],atol=1e-7,rtol=1e-10):
            raise ValueError(f"A1 differs from P05 {col}.")
    if not np.allclose(a.Alpha,b.Alpha,equal_nan=True) or not a.Monsoon.equals(b.Monsoon):
        raise ValueError("A1 alpha or monsoon differs from P05.")
    return len(a),float(np.max(np.abs(a.Ridge-b.Ridge)))

def paired_metrics(p05,pred,blocks,B,seed,common_end):
    metrics=[];comparisons=[]
    for keys,g in pred.groupby(["Basis","Weighting","Experiment","Target","Predictor_Window"],sort=False):
        base=dict(zip(["Basis","Weighting","Experiment","Target","Predictor_Window"],keys))
        for period,end in [("Available",None),("Common_end",common_end)]:
            d=g if end is None else g[g.Year<=end]
            p=d.pivot(index="Year",columns="Specification",values=["Observed","Ridge","Climatology","Persistence"]).sort_index()
            ref="F00";y=p["Observed"][ref].to_numpy();n=len(y)
            for x in ("Observed","Climatology","Persistence"):
                if not np.allclose(p[x],p[x][ref].to_numpy()[:,None],atol=1e-8,rtol=0):
                    raise ValueError("Targets/benchmarks differ between specifications.")
            for key,z in d.groupby("Specification"):
                for rec in p05.metrics(z.sort_values("Year")):
                    metrics.append({**base,"Evaluation_Window":period,"Specification":key,**rec})
            # Bootstrap only available window; common-end point sensitivity included in metrics.
            if period!="Available":continue
            error={k:(p["Ridge"][k].to_numpy()-y)**2 for k in [*FIXED,*CAND]}
            for L in blocks:
                # Seed reset per configuration: aligned resamples across target comparisons.
                rng=np.random.default_rng(np.random.SeedSequence([seed,L,n]))
                starts=rng.integers(0,n,size=(B,(n+L-1)//L))
                idx=((starts[:,:,None]+np.arange(L))%n).reshape(B,-1)[:,:n]
                r={k:np.sqrt(v[idx].mean(axis=1)) for k,v in error.items()}
                for old,new,label in CONTRASTS:
                    diff=r[old]-r[new];lo,hi=np.quantile(diff,[.025,.975])
                    comparisons.append({**base,"Evaluation_Window":period,"N_Test":n,"Reference":old,
                                        "Alternative":new,"Contrast":label,"Block_Length":L,"Replicates":B,
                                        "RMSE_reduction_mm":np.sqrt(error[old].mean())-np.sqrt(error[new].mean()),
                                        "CI_lo_mm":lo,"CI_hi_mm":hi,"Nominal_CI_excludes_zero":bool(lo>0 or hi<0)})
    return pd.DataFrame(metrics),pd.DataFrame(comparisons)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",help="Optional project root")
    ap.add_argument("--replicates",type=int,default=5000)
    ap.add_argument("--seed",type=int,default=20261229)
    args=ap.parse_args()
    if args.replicates<1000:raise ValueError("Use at least 1000 replicates.")
    here=Path(__file__).resolve().parent
    m=module(here/"06_p04_coefficient_audit.py","audit06")
    root=m.root_for(args.root);d,aligned,raw,receipt=m.load(root)
    p04=root/"OUTPUT"/"TABLES"/"P04";l04=root/"OUTPUT"/"LOGS"/"P04"
    l06=l04/"P04_06_audit_summary.json";l07=l04/"P04_07_signal_summary.json"
    a06=verify_log(m,root,l06,p04);a07=verify_log(m,root,l07,p04)
    for a in (a06,a07):
        for key,path in [("aligned",aligned),("raw",raw),("p01_manifest",receipt)]:
            if a["input_sha256"][key]!=m.sha(path):raise ValueError(f"Input {key} changed; rerun P04 prerequisites")
    if a07["input_sha256"]["step06_log"]!=m.sha(l06):raise ValueError("Rerun 07 after changes to 06.")
    p05script=root/"SCRIPTS"/"P05_AGGREGATION"/"03_run_aggregation_experiments.py"
    p05=module(p05script,"aggregation03")
    l05=root/"OUTPUT"/"LOGS"/"P05"/"P05_experiment_summary.json"
    a05=verify_log(m,root,l05,root/"OUTPUT"/"TABLES"/"P05")
    if a05["input_sha256"]!=m.sha(aligned) or a05["alpha_grid"]!=p05.ALPHAS or a05["inner_min_train"]!=p05.MIN_INNER or a05["monsoon_candidates"]!=p05.MONSOONS:
        raise ValueError("P05 data/settings changed; rerun 03.")
    first=int(a05["first_test_year"])
    ref=pd.read_csv(p04/"P04_06_coefficients.csv")
    print("\n=== PAKET 4 | MODEL SPECIFICATION SENSITIVITY ===",flush=True)
    print(f"Project: {root}\n[PASS] P01, P04 steps 06/07 and P05 step 03 verified.",flush=True)
    coeff=[];models=[];tests=[];effects=[];pred=[]
    for basis in m.BASES:
        for w in m.WEIGHTS:
            g=d[(d.Basis==basis)&(d.Weighting==w)].sort_values("Year")
            for experiment,(target,window) in TARGETS.items():
                base={"Basis":basis,"Weighting":w,"Experiment":experiment,"Target":target,"Predictor_Window":window}
                c,mo,t,e,f=insample(m,g,{**base,"N":len(g)},target,window)
                if experiment!="E2":
                    q=ref[(ref.Basis==basis)&(ref.Weighting==w)&(ref.Season==target)&(ref.Method=="OLS")].set_index("Index").reindex(INDICES)
                    if not np.allclose(f["Beta"][1:],q.Beta,atol=1e-10,rtol=1e-10):raise ValueError("Fixed five-index OLS differs from step 06")
                coeff+=c;models+=mo;tests+=t;effects+=e;pred+=oos(p05,g,base,target,window,first)
            print(f"[PASS] {basis:13} / {w:15} | OLS & nested rolling Ridge",flush=True)
    pred=add_e4(pd.DataFrame(pred))
    nclose,maxdiff=verify_p05(pred,root)
    print(f"[PASS] A1 matches P05 on {nclose} target-year rows | max prediction diff {maxdiff:.3e} mm",flush=True)
    t=pd.DataFrame(tests)
    # One family = 6 target/window × 7 prespecified nested contrasts = 42 per aggregation config.
    for method in ("OLS","HC3","HAC1","HAC2","HAC3"):
        t[f"q_BH_42_{method}"]=t.groupby(["Basis","Weighting"])[f"Added_p_{method}"].transform(m.bh)
    met,paired=paired_metrics(p05,pred,[1,2,3,4],args.replicates,args.seed,int(a05["common_end"]))
    def primary(f):return f[(f.Basis=="Calendar")&(f.Weighting=="equal_dasarian")]
    print("\n--- Primary: interaction added to full five-index OLS ---")
    print(primary(t)[lambda a:a.Contrast=="Interaction_with_WNPMI"][["Experiment","Delta_R2","Nested_p","Added_p_HAC2","q_BH_42_HAC2"]].to_string(index=False,float_format=lambda v:f"{v:.5f}"))
    print("\n--- Primary: nested rolling Ridge RMSE skill ---")
    q=primary(met);q=q[(q.Model=="Ridge")&(q.Evaluation_Window=="Available")]
    print(q.pivot(index="Experiment",columns="Specification",values="RMSE_Skill").reindex(columns=[*FIXED,*CAND]).to_string(float_format=lambda v:f"{v:.4f}"))
    print("\n--- Primary: D1 WNPMI and interaction contrasts (block 3; positive = improvement) ---")
    u=primary(paired);u=u[(u.Experiment=="E3")&(u.Block_Length==3)]
    print(u[["Reference","Alternative","Contrast","RMSE_reduction_mm","CI_lo_mm","CI_hi_mm"]].to_string(index=False,float_format=lambda v:f"{v:.3f}"))
    frames={"P04_08_OLS_coefficients.csv":pd.DataFrame(coeff),"P04_08_OLS_fit.csv":pd.DataFrame(models),
            "P04_08_OLS_nested_tests.csv":t,"P04_08_conditional_slopes.csv":pd.DataFrame(effects),
            "P04_08_OOS_predictions.csv":pred,"P04_08_OOS_performance.csv":met,
            "P04_08_OOS_paired_bootstrap.csv":paired}
    output={}
    for name,f in frames.items():
        path=p04/name;f.to_csv(path,index=False,encoding="utf-8-sig",float_format="%.12g")
        output[name]={"rows":len(f),"sha256":m.sha(path)}
    log={"status":"PASS","run_utc":datetime.now(timezone.utc).isoformat(),
         "input_sha256":{"aligned":m.sha(aligned),"raw":m.sha(raw),"p01_manifest":m.sha(receipt),
                         "step06_log":m.sha(l06),"step07_log":m.sha(l07),"step03_log":m.sha(l05)},
         "outputs":output,"fixed_factorial":FIXED,"candidate_factorial":CAND,"first_test_year":first,
         "P05_match_N":nclose,"P05_match_maxdiff_mm":maxdiff,"bootstrap_blocks":[1,2,3,4],
         "replicates":args.replicates,"seed":args.seed,
         "OLS":"Same five-index OLS as team; factorial WNPMI and raw-product interaction, plus fixed single monsoon models; standardized target and features (sample SD), HC3 and HAC diagnostics; no in-sample model selection.",
         "conditional_slopes":"Raw-product interaction standardized as separate predictor, conditional slopes in mm per index SD at partner mean +/-1 SD; point estimates only.",
         "OOS":"Same expanding nested alpha tuning as P05; candidate family selects monsoon on inner train only; fixed-index family retains 4 or 5 indices, interaction optional. A1 reproduces P05. E4 sums 4 seasonal predictions.",
         "FDR":"BH across 42 nested OLS contrasts for each covariance method and aggregation configuration. Nominal percentile bootstrap CIs for each OOS contrast; no multiplicity adjustment.",
         "limitations":["Contemporaneous conditional reconstruction, not lead-time forecast or causal proof.",
                        "Small sample; HAC t approximation and conditional OOS error bootstrap are sensitivity diagnostics.",
                        "OOS bootstrap resamples saved paired errors, not full refitting; no selection by outer test scores.",
                        "In-sample and OOS comparisons answer different questions."]}
    (l04/"P04_08_model_sensitivity_summary.json").write_text(json.dumps(log,indent=2),encoding="utf-8")
    print("\nP04 STEP 08 COMPUTATION PASSED")
    print("Tables: OUTPUT/TABLES/P04\nLog:    OUTPUT/LOGS/P04/P04_08_model_sensitivity_summary.json")
    print("No raw/processed data, P05 or previous P04 tables were modified.")

if __name__=="__main__":
    try:main()
    except Exception as exc:
        print(f"ERROR: {exc}",file=sys.stderr);raise SystemExit(1)
