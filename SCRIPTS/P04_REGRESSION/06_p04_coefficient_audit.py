#!/usr/bin/env python3
"""P04 / step 06: compute seasonal coefficient tables and robust inference.

Uses the verified aligned P01 dataset; never modifies raw/processed inputs or P05.
Dependencies: numpy, pandas, scipy. Python 3.10+.
Run: python SCRIPTS/P04_REGRESSION/06_p04_coefficient_audit.py
Optional --root PATH. Nominal and adjusted p-values are descriptive evidence,
not prospective forecast skill or proof of causality.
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
from scipy import stats
import scipy

RAW="Aceh_1_DataDasarian.xlsx"
ALIGNED="Aceh_E1_E4_Aligned.csv"
SEASONS=["R1","R2","D1","D2","Annual"]
INDICES=["NINO_3.4","DMI","AUSMI","IMI","WNPMI"]
BASES={"Calendar": list(range(1991,2025)), "OctSep_End":list(range(1992,2025)),
       "FebJan_Start":list(range(1991,2024))}
WEIGHTS=["equal_dasarian","day_weighted"]
METHODS=["OLS","HC3","HAC1","HAC2","HAC3"]
def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def root_for(explicit):
    if explicit:
        options=[Path(explicit).expanduser().resolve()]
    else:
        options=[]
        for seed in (Path(__file__).resolve().parent,Path.cwd()):
            options.extend([seed,*seed.parents])
    for r in options:
        if (r/"DATA"/"RAW"/RAW).is_file() and (r/"DATA"/"PROCESSED"/ALIGNED).is_file():
            return r
    raise FileNotFoundError("Project not found. Run P01 scripts 01 and 02, or supply --root.")

def load(root):
    p=root/"DATA"/"PROCESSED"/ALIGNED
    raw=root/"DATA"/"RAW"/RAW
    receipt=root/"OUTPUT"/"LOGS"/"P01"/"P01_aggregation_summary.json"
    manifest=json.loads(receipt.read_text(encoding="utf-8"))
    if manifest.get("status")!="PASS" or manifest.get("raw_sha256")!=sha(raw):
        raise ValueError("Raw input does not match P01 manifest. Rerun P01 scripts 01 and 02.")
    if manifest["outputs"][ALIGNED]["sha256"]!=sha(p):
        raise ValueError("Aligned CSV differs from P01 manifest. Rerun script 02.")
    d=pd.read_csv(p)
    needed=["Basis","Weighting","Year"]+[f"{s}_{v}" for s in SEASONS for v in ["Rainfall_mm",*INDICES]]
    if not set(needed).issubset(d.columns):
        raise ValueError("Missing columns in P01 alignment.")
    if len(d)!=manifest["outputs"][ALIGNED]["rows"] or d.duplicated(["Basis","Weighting","Year"]).any():
        raise ValueError("Aligned data row count or keys invalid.")
    if not np.isfinite(d[needed[2:]].to_numpy(float)).all():
        raise ValueError("Nonfinite numeric input.")
    if set(d.Basis)!=set(BASES) or set(d.Weighting)!=set(WEIGHTS):
        raise ValueError("Unexpected set of year bases or index weights.")
    if not np.allclose(d.Annual_Rainfall_mm,d[[s+"_Rainfall_mm" for s in SEASONS[:4]]].sum(axis=1),
                       rtol=0,atol=1e-8):
        raise ValueError("Annual seasonal sum does not close.")
    for basis,years in BASES.items():
        for w in WEIGHTS:
            z=d[(d.Basis==basis)&(d.Weighting==w)].sort_values("Year")
            if z.Year.tolist()!=years:
                raise ValueError(f"Incomplete annual labels: {basis}/{w}")
    return d,p,raw,receipt

def zscore(a):
    a=np.asarray(a,dtype=float)
    sd=a.std(axis=0,ddof=1)
    if np.any(sd<=1e-12):
        raise ValueError("Constant input cannot be standardized.")
    return (a-a.mean(axis=0))/sd

def bh(p):
    """Benjamini-Hochberg step-up adjusted p-values, preserving original order."""
    p=np.asarray(p,float)
    if not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError("Invalid p-values for FDR.")
    idx=np.argsort(p,kind="stable");m=len(p)
    out=np.empty(m)
    out[idx]=np.minimum(1,np.minimum.accumulate((p[idx]*m/np.arange(1,m+1))[::-1])[::-1])
    return out

def fit(y,x):
    n=len(y)
    X=np.column_stack((np.ones(n),x))
    k=X.shape[1];df=n-k
    if np.linalg.matrix_rank(X)!=k or df<=3:
        raise ValueError("Singular or insufficient OLS design.")
    bread=np.linalg.inv(X.T@X)
    beta=np.linalg.lstsq(X,y,rcond=None)[0]
    e=y-X@beta;rss=float(e@e); tss=float((y-y.mean())@(y-y.mean()))
    if rss<=0 or tss<=0:
        raise ValueError("Zero variance or zero residual variance.")
    r2=1-rss/tss
    F=((tss-rss)/(k-1))/(rss/df)
    # Gaussian OLS log likelihood includes intercept but not variance in IC parameter count,
    # matching conventional statsmodels OLS AIC/BIC used by the team.
    ll=-n/2*(np.log(2*np.pi)+1+np.log(rss/n))
    cov={"OLS":rss/df*bread}
    h=np.einsum("ij,jk,ik->i",X,bread,X)
    if np.any(h>=1-1e-10):
        raise ValueError("Leverage too high for HC3.")
    u=X*(e/(1-h))[:,None]
    cov["HC3"]=bread@(u.T@u)@bread
    # Bartlett/Newey-West HAC, finite-sample multiplier n/(n-k).
    # Consecutive rows are consecutive aggregation-year labels (checked on load).
    score=X*e[:,None]
    for L in (1,2,3):
        meat=score.T@score
        for lag in range(1,L+1):
            C=score[lag:].T@score[:-lag]
            meat+=(1-lag/(L+1))*(C+C.T)
        cov[f"HAC{L}"]=(n/df)*bread@meat@bread
    crit=stats.t.ppf(.975,df)
    tests={}
    for method,V in cov.items():
        diag=np.diag(V)
        if np.any(diag<=0):
            raise ValueError(f"Nonpositive covariance diagonal: {method}")
        se=np.sqrt(diag);t=beta/se;p=2*stats.t.sf(abs(t),df)
        tests[method]={"SE":se,"t":t,"p":p,"CI_low":beta-crit*se,"CI_high":beta+crit*se}
    return {"Beta":beta,"Tests":tests,"R2":r2,"Adj_R2":1-(1-r2)*(n-1)/df,
            "Model_F":F,"Model_p":stats.f.sf(F,k-1,df),"AIC":-2*ll+2*k,
            "BIC":-2*ll+np.log(n)*k,"RSS":rss,"Residual":e,"DF":df,
            "N":n,"K":k,"Max_Leverage":float(h.max()),"Condition_Number":float(np.linalg.cond(X)),
            "Residual_Lag1_r":float(np.corrcoef(e[:-1],e[1:])[0,1]),
            "Durbin_Watson":float(np.diff(e)@np.diff(e)/rss)}

def fit_all(d):
    correlations=[];coefficients=[];models=[];wnpmi=[];shifts=[];lookup={}
    for basis in BASES:
        for weight in WEIGHTS:
            g=d[(d.Basis==basis)&(d.Weighting==weight)].sort_values("Year")
            for season in SEASONS:
                base=dict(Basis=basis,Weighting=weight,Season=season,
                          N=len(g),First_Year=int(g.Year.min()),Last_Year=int(g.Year.max()))
                yraw=g[f"{season}_Rainfall_mm"].to_numpy(float)
                xraw=g[[f"{season}_{i}" for i in INDICES]].to_numpy(float)
                y=zscore(yraw);x=zscore(xraw)
                full=fit(y,x);reduced=fit(y,x[:,:4])
                vif=(np.diag(np.linalg.inv(x.T@x))*(len(y)-1))
                m={k:float(full[k]) for k in ("R2","Adj_R2","Model_F","Model_p","AIC","BIC","RSS",
                                                "Max_Leverage","Condition_Number","Residual_Lag1_r","Durbin_Watson")}
                models.append({**base,**m,"DF_Residual":full["DF"]})
                for k,val in m.items():
                    lookup[(basis,weight,season,"ALL",k)]=val
                for j,index in enumerate(INDICES):
                    pr=stats.pearsonr(yraw,xraw[:,j])
                    correlations.append({**base,"Index":index,"Pearson_r":pr.statistic,"Pearson_p":pr.pvalue})
                    for k,v in [("Pearson_r",pr.statistic),("Pearson_p",pr.pvalue),("Beta",full["Beta"][j+1]),("VIF",vif[j]),("R2",full["R2"]),("Adj_R2",full["Adj_R2"])]:
                        lookup[(basis,weight,season,index,k)]=v
                    for method in METHODS:
                        q=full["Tests"][method]
                        row={**base,"Index":index,"Method":method,"Beta":full["Beta"][j+1],
                             "Slope_mm_per_index_SD":full["Beta"][j+1]*yraw.std(ddof=1),
                             "VIF":vif[j],**{k:q[k][j+1] for k in ("SE","t","p","CI_low","CI_high")}}
                        coefficients.append(row)
                        if method=="OLS":
                            for k in ("SE","t","p","CI_low","CI_high"):
                                lookup[(basis,weight,season,index,k)]=row[k]
                diff=reduced["RSS"]-full["RSS"]
                nf=diff/(full["RSS"]/full["DF"])
                npv=stats.f.sf(nf,1,full["DF"])
                if not np.isclose(nf,full["Tests"]["OLS"]["t"][-1]**2,atol=1e-9,rtol=1e-9):
                    raise ValueError("Nested F and WNPMI t² disagree.")
                row={"Reduced_R2":reduced["R2"],"Full_R2":full["R2"],"Delta_R2":full["R2"]-reduced["R2"],
                     "Reduced_Adj_R2":reduced["Adj_R2"],"Full_Adj_R2":full["Adj_R2"],
                     "Delta_Adj_R2":full["Adj_R2"]-reduced["Adj_R2"],"Partial_R2":diff/reduced["RSS"],
                     "Nested_F":nf,"Nested_p":npv,"Delta_AIC":full["AIC"]-reduced["AIC"],
                     "Delta_BIC":full["BIC"]-reduced["BIC"],"Beta_WNPMI":full["Beta"][-1],
                     **{f"WNPMI_p_{method}":full["Tests"][method]["p"][-1] for method in METHODS}}
                wnpmi.append({**base,**row})
                for k,v in row.items():
                    lookup[(basis,weight,season,"WNPMI",k)]=v
                for j,index in enumerate(INDICES[:4]):
                    v0=reduced["Beta"][j+1];v1=full["Beta"][j+1]
                    br={"Reduced_Beta":v0,"Full_Beta":v1,"Delta_Beta":v1-v0}
                    shifts.append({**base,"Index":index,**br})
                    for k,v in br.items():
                        lookup[(basis,weight,season,index,k)]=v
    c=pd.DataFrame(correlations);b=pd.DataFrame(coefficients);w=pd.DataFrame(wnpmi)
    # Predeclare FDR families: 25 season/annual × index tests per configuration,
    # separately for Pearson and each SE estimator; not pooled across sensitivity runs.
    c["q_BH_25"]=c.groupby(["Basis","Weighting"])["Pearson_p"].transform(bh)
    b["q_BH_25"]=b.groupby(["Basis","Weighting","Method"])["p"].transform(bh)
    for frame,pcol,qcol in [(c,"Pearson_p","q_BH_25"),(b,"p","q_BH_25")]:
        frame["Nominal_p_lt_0p05"]=frame[pcol]<.05
        frame["FDR_q_lt_0p05"]=frame[qcol]<.05
    # Separate exploratory family of 5 incremental WNPMI tests per configuration.
    w["WNPMI_q_BH_5_OLS"]=w.groupby(["Basis","Weighting"])["Nested_p"].transform(bh)
    for method in METHODS[1:]:
        w[f"WNPMI_q_BH_5_{method}"]=w.groupby(["Basis","Weighting"])[f"WNPMI_p_{method}"].transform(bh)
    return c,b,pd.DataFrame(models),w,pd.DataFrame(shifts),lookup

def self_check():
    assert np.allclose(bh([.01,.04,.03,.2]),[.04,.0533333333333333,.0533333333333333,.2])
    # Regression fixture with a known exact intercept and a nonzero residual.
    x=np.arange(8,dtype=float)[:,None]
    y=3+2*x[:,0]+np.array([1,-1,0,0,0,0,-1,1],float)
    f=fit(y,x)
    if not np.allclose(f["Beta"],[3,2],atol=1e-10):
        raise AssertionError("OLS fixture failed.")

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",help="Optional project root")
    args=ap.parse_args()
    self_check()
    root=root_for(args.root)
    print("\n=== PAKET 4 | COEFFICIENT AUDIT ===")
    print(f"Project: {root}")
    d,aligned,raw,receipt=load(root)
    print("[PASS] P01 manifest hashes, complete years, annual-seasonal closure.")
    c,b,m,w,s,lookup=fit_all(d)
    if len(c)!=150 or len(b)!=750 or len(m)!=30 or len(w)!=30 or len(s)!=120:
        raise AssertionError("Unexpected audit/model output size.")
    print("[PASS] 30 five-index OLS models + 30 reduced models; 6 aggregation configurations.")
    print("[PASS] Classical OLS, HC3, HAC lags 1-3; FDR separately per 25-test family.")
    primary_c=c[(c.Basis=="Calendar")&(c.Weighting=="equal_dasarian")]
    primary_b=b[(b.Basis=="Calendar")&(b.Weighting=="equal_dasarian")]
    print("\n--- Primary: Pearson (nominal p < 0.05) ---")
    print(primary_c[primary_c.Nominal_p_lt_0p05][["Season","Index","Pearson_r","Pearson_p","q_BH_25"]].to_string(index=False,float_format=lambda z:f"{z:.5f}"))
    p=primary_b[primary_b.Method=="OLS"]
    print("\n--- Primary: OLS coefficient (nominal p < 0.05) ---")
    lead=p[p.Nominal_p_lt_0p05][["Season","Index","Beta","SE","p","q_BH_25"]]
    print(lead.to_string(index=False,float_format=lambda z:f"{z:.5f}"))
    print("\nPrimary FDR significance counts (25 hypotheses per method):")
    print(f"Pearson: {int(primary_c.FDR_q_lt_0p05.sum())}/25")
    print(primary_b.groupby("Method",sort=False)[["Nominal_p_lt_0p05","FDR_q_lt_0p05"]].sum().to_string())
    print("\n--- Primary: incremental WNPMI (in-sample) ---")
    print(w[(w.Basis=="Calendar")&(w.Weighting=="equal_dasarian")][["Season","Delta_R2","Partial_R2","Nested_p","WNPMI_p_HAC2"]].to_string(index=False,float_format=lambda z:f"{z:.5f}"))
    tables=root/"OUTPUT"/"TABLES"/"P04"; logs=root/"OUTPUT"/"LOGS"/"P04"
    tables.mkdir(parents=True,exist_ok=True);logs.mkdir(parents=True,exist_ok=True)
    # Names unique to step 06; avoid overwriting other packages/steps.
    frames={"P04_06_pearson.csv":c,
            "P04_06_coefficients.csv":b,"P04_06_model_diagnostics.csv":m,
            "P04_06_wnpmi_increment.csv":w,"P04_06_wnpmi_coefficient_shift.csv":s}
    output={}
    for name,frame in frames.items():
        path=tables/name
        frame.to_csv(path,index=False,encoding="utf-8-sig",float_format="%.12g")
        output[name]={"rows":len(frame),"sha256":sha(path)}
    log={"status":"PASS",
         "timestamp_utc":datetime.now(timezone.utc).isoformat(),"python":platform.python_version(),
         "numpy":np.__version__,"pandas":pd.__version__,"scipy":scipy.__version__,
         "input_sha256":{"aligned":sha(aligned),"raw":sha(raw),"p01_manifest":sha(receipt)},
         "outputs":output,"primary":"Calendar/equal_dasarian; N=34",
         "model":"Five simultaneous standardized climate indices, standardized rainfall, sample SD ddof=1, intercept; no ENSO×IOD interaction.",
         "robust_se":"HC3; Bartlett/Newey-West HAC with lags 1,2,3 and n/(n-k) correction. Approximate t inference with n-k df. No between-season contrasts; step 07 handles dependence across season models.",
         "fdr":"BH separately by basis/weighting/method within 25 Pearson or coefficient tests; separate exploratory 5 WNPMI tests. Nominal FDR cannot eliminate temporal dependence of Pearson p-values.",
         "limitations":["Contemporaneous in-sample association; no operational forecast or causal claim.",
                        "R1 calendar Jan+Oct-Dec is non-contiguous; alternative complete-season bases and index-weighting sensitivity reported.",
                        "HAC estimates and t approximation may be unstable at N=33-34; FDR and robust SE are sensitivity diagnostics, not definitive inference.",
                        "AIC/BIC evaluate in-sample fit/complexity, not forecast accuracy."]}
    (logs/"P04_06_audit_summary.json").write_text(json.dumps(log,indent=2),encoding="utf-8")
    print("\nP04 STEP 06 COMPUTATION PASSED")
    print("Tables: OUTPUT/TABLES/P04")
    print("Log:    OUTPUT/LOGS/P04/P04_06_audit_summary.json")
    print("No files in DATA or P05 were modified.")

if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}",file=sys.stderr)
        raise SystemExit(1)
