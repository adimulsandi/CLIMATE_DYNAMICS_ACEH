#!/usr/bin/env python3
"""P04 step 07: paired seasonal contrasts and additive common-predictor diagnostics.

Requires 06_p04_coefficient_audit.py beside this file and a verified P04 step 06
run. Uses only numpy/pandas/scipy; does not modify P01, P05 or step 06 output.
Run: python SCRIPTS/P04_REGRESSION/07_p04_signal_mechanism.py
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import importlib.util
from itertools import combinations
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy import stats

SEASONS=["R1","R2","D1","D2"]
ALL=SEASONS+["Annual"]
INDICES=["NINO_3.4","DMI","AUSMI","IMI","WNPMI"]
WINDOWS=["Annual","D1"]
PAIRS=list(combinations(range(4),2))
EPS=1e-12

def module06():
    p=Path(__file__).resolve().with_name("06_p04_coefficient_audit.py")
    if not p.is_file():
        raise FileNotFoundError(f"Keep script 06 next to script 07: {p}")
    spec=importlib.util.spec_from_file_location("p04_audit",p)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m,p

def verify(m,root,aligned,raw,receipt):
    log=root/"OUTPUT"/"LOGS"/"P04"/"P04_06_audit_summary.json"
    a=json.loads(log.read_text(encoding="utf-8"))
    if a.get("status")!="PASS":
        raise ValueError("Step 06 must pass before step 07.")
    for key,p in [("aligned",aligned),("raw",raw),("p01_manifest",receipt)]:
        if a["input_sha256"][key]!=m.sha(p):
            raise ValueError(f"Input {key} differs from step 06; rerun 06.")
    for name,meta in a["outputs"].items():
        p=root/"OUTPUT"/"TABLES"/"P04"/name
        if m.sha(p)!=meta["sha256"]:
            raise ValueError(f"Step 06 output changed: {name}; rerun 06.")
    b=pd.read_csv(root/"OUTPUT"/"TABLES"/"P04"/"P04_06_coefficients.csv")
    return log,b

def raw_arrays(g):
    y=g[[f"{s}_Rainfall_mm" for s in ALL]].to_numpy(float)
    x=np.stack([g[[f"{s}_{i}" for i in INDICES]].to_numpy(float) for s in ALL],axis=0)
    return y,x

def design(x):
    z=(x-x.mean(0))/x.std(0,ddof=1)
    return np.column_stack([np.ones(len(z)),z])

def contrast_tests(y,x,base,m):
    # Fully interacted four-season OLS in standardized units, equivalent to
    # separate regressions; aggregate the score vectors for the same year.
    n=len(y);k=6;tot=4*k
    betas=np.zeros((4,k));bread=np.zeros((tot,tot));scores=np.zeros((n,tot))
    for s in range(4):
        X=design(x[s]);Y=m.zscore(y[:,s])
        b=np.linalg.lstsq(X,Y,rcond=None)[0];e=Y-X@b
        sl=slice(s*k,(s+1)*k)
        betas[s]=b;bread[sl,sl]=np.linalg.inv(X.T@X);scores[:,sl]=X*e[:,None]
    # CR1 correction with G=n paired year clusters; F tests use G-1 df for
    # approximate cluster inference. This does not account for serial
    # dependence across year clusters; block-bootstrap CIs address sensitivity.
    correction=(n/(n-1))*((4*n-1)/(4*n-tot))
    V=correction*bread@(scores.T@scores)@bread
    b=betas.ravel()
    def test(R):
        d=R@b;S=R@V@R.T
        rank=np.linalg.matrix_rank(S)
        if rank!=len(R):raise ValueError("Rank-deficient cluster covariance contrast")
        F=float(d@np.linalg.solve(S,d)/rank)
        return F,float(stats.f.sf(F,rank,n-1))
    def contrast(s,t,j):
        a=np.zeros(tot);a[s*k+j+1]=1;a[t*k+j+1]=-1
        return a
    omnibus=[];pair_rows=[];joint=[]
    for j,index in enumerate(INDICES):
        R=np.stack([contrast(0,t,j) for t in (1,2,3)])
        joint.extend(R)
        F,p=test(R)
        omnibus.append({**base,"Index":index,"DF1":3,"DF2":n-1,"F_CR1":F,"p_CR1":p})
        for s,t in PAIRS:
            r=contrast(s,t,j);diff=float(r@b);se=float(np.sqrt(r@V@r))
            F,p=test(r[None,:]);crit=stats.t.ppf(.975,n-1)
            pair_rows.append({**base,"Index":index,"Season_A":SEASONS[s],"Season_B":SEASONS[t],
                              "Beta_A":betas[s,j+1],"Beta_B":betas[t,j+1],"Difference_A_minus_B":diff,
                              "SE_CR1":se,"CI_lo_CR1":diff-crit*se,"CI_hi_CR1":diff+crit*se,"p_CR1":p})
    F,p=test(np.stack(joint))
    omnibus.append({**base,"Index":"ALL","DF1":15,"DF2":n-1,"F_CR1":F,"p_CR1":p})
    return betas[:,1:],omnibus,pair_rows

def common_point(y,x,base):
    coef=[];budgets=[];fits=[];raw_slopes=[]
    for window in WINDOWS:
        X=design(x[ALL.index(window)])
        B=np.linalg.lstsq(X,y,rcond=None)[0] # six rows × five targets; mm per predictor SD
        if not np.allclose(B[:,:4].sum(1),B[:,4],rtol=1e-11,atol=1e-8):
            raise ValueError(f"Common-window slope additivity failed: {base}/{window}")
        raw_slopes.append(B[1:].T)
        yh=X@B;res=y-yh
        if not np.allclose(yh[:,:4].sum(1),yh[:,4],atol=1e-8,rtol=1e-11):
            raise ValueError("Fitted annual closure failed")
        for j,index in enumerate(INDICES):
            b=B[1+j,:4];pos=float(np.maximum(b,0).sum());neg=float(np.minimum(b,0).sum())
            gross=pos-neg;net=float(B[1+j,4])
            ratio=1-abs(net)/gross if gross>EPS else np.nan
            for z,season in enumerate(ALL):
                coef.append({**base,"Predictor_Window":window,"Index":index,"Target":season,
                             "Slope_mm_per_index_SD":B[1+j,z],
                             "Slope_standardized_target":B[1+j,z]/y[:,z].std(ddof=1)})
            budgets.append({**base,"Predictor_Window":window,"Index":index,
                            **{f"{s}_mm_per_SD":b[z] for z,s in enumerate(SEASONS)},
                            "Positive_sum_mm":pos,"Negative_sum_mm":neg,"Gross_abs_mm":gross,
                            "Annual_net_mm":net,"Cancellation_fraction":np.clip(ratio,0,1),
                            "Closure_mm":float(b.sum()-net)})
        # Observed, fitted and residual variance budgets with same common design.
        # R² shows in-sample fit only; covariance decomposition uses sample variance.
        for z,season in enumerate(ALL):
            vy=float(y[:,z].var(ddof=1));vf=float(yh[:,z].var(ddof=1));ve=float(res[:,z].var(ddof=1))
            if not np.isclose(vy,vf+ve,atol=1e-6,rtol=1e-10):
                raise ValueError("OLS variance decomposition failed")
            fits.append({**base,"Predictor_Window":window,"Target":season,"Observed_var_mm2":vy,
                         "Fitted_var_mm2":vf,"Residual_var_mm2":ve,"R2":vf/vy})
        for label,array in [("Observed",y),("Fitted",yh),("Residual",res)]:
            cov=np.cov(array[:,:4],rowvar=False,ddof=1);own=float(np.trace(cov));cross=float(cov.sum()-own)
            total=float(array[:,4].var(ddof=1))
            if not np.isclose(total,own+cross,atol=1e-6,rtol=1e-10):
                raise ValueError("Common design variance closure failed")
            fits.append({**base,"Predictor_Window":window,"Target":f"Budget_{label}",
                         "Own_var_mm2":own,"Cross_cov_mm2":cross,"Annual_var_mm2":total})
    return np.array(raw_slopes),coef,budgets,fits

def circular(n,L,B,rng):
    start=rng.integers(0,n,size=(B,(n+L-1)//L))
    return ((start[:,:,None]+np.arange(L))%n).reshape(B,-1)[:,:n]

def batch_fit(x,y,standardize_y):
    # x: B × n × 5; y: B × n × target(s).
    # Recompute the sample scaling and refit every resample.
    sx=x.std(axis=1,ddof=1);sy=y.std(axis=1,ddof=1)
    good=np.all(sx>EPS,axis=1)
    if standardize_y:good&=np.all(sy>EPS,axis=1)
    z=(x-x.mean(axis=1,keepdims=True))/np.where(sx>EPS,sx,1)[:,None,:]
    X=np.concatenate([np.ones((*z.shape[:2],1)),z],axis=2)
    Y=(y-y.mean(axis=1,keepdims=True))/np.where(sy>EPS,sy,1)[:,None,:] if standardize_y else y
    sv=np.linalg.svd(X,compute_uv=False)
    good&=(sv[:,-1]>sv[:,0]*1e-10)
    B=np.full((len(x),5,y.shape[-1]),np.nan)
    if good.any():
        XX=X[good];YY=Y[good]
        XT=XX.transpose(0,2,1)
        B[good]=np.linalg.solve(XT@XX,XT@YY)[:,1:,:]
    return B,good

def boot(y,x,base,local,common,L,B,rng):
    n=len(y);out_local=[];out_common=[];valid_count=0
    for start in range(0,B,250):
        size=min(250,B-start);idx=circular(n,L,size,rng);Y=y[idx]
        l=[];c=[];good=np.ones(size,dtype=bool)
        for s in range(4):
            a,g=batch_fit(x[s][idx],Y[:,:,s:s+1],True)
            l.append(a[:,:,0]);good&=g
        for w in WINDOWS:
            a,g=batch_fit(x[ALL.index(w)][idx],Y,False)
            # B x five predictors x five targets -> B x target x predictor
            c.append(a.transpose(0,2,1));good&=g
        lb=np.stack(l,axis=1);cb=np.stack(c,axis=1)
        if good.any():
            cb=cb[good]
            if not np.allclose(cb[:,:,:4,:].sum(axis=2),cb[:,:,4,:],rtol=1e-8,atol=1e-6):
                raise ValueError("Bootstrap common-window slope additivity failed")
            out_local.append(lb[good]);out_common.append(cb);valid_count+=int(good.sum())
    if valid_count<.99*B:
        raise ValueError(f"Too many invalid bootstrap draws: {valid_count}/{B}")
    l=np.concatenate(out_local);c=np.concatenate(out_common)
    bbase={**base,"Block_Length":L,"Replicates_requested":B,"Replicates_valid":valid_count}
    contrasts=[];coef=[];cancel=[]
    # All 30 two-season contrasts, rather than select extremes from data.
    for j,index in enumerate(INDICES):
        for a,b in PAIRS:
            d=l[:,a,j]-l[:,b,j];lo,hi=np.quantile(d,[.025,.975])
            # Same resampled label vector for both seasons, preserving dependence.
            contrasts.append({**bbase,"Index":index,"Season_A":SEASONS[a],"Season_B":SEASONS[b],
                              "Difference_A_minus_B":local[a,j]-local[b,j],"CI_lo":lo,"CI_hi":hi,
                              "Nominal_CI_excludes_zero":bool(lo>0 or hi<0)})
    for w,window in enumerate(WINDOWS):
        for j,index in enumerate(INDICES):
            for z,season in enumerate(ALL):
                lo,hi=np.quantile(c[:,w,z,j],[.025,.975])
                coef.append({**bbase,"Predictor_Window":window,"Target":season,"Index":index,
                             "Slope_mm_per_index_SD":common[w,z,j],"CI_lo_mm":lo,"CI_hi_mm":hi,
                             "Nominal_CI_excludes_zero":bool(lo>0 or hi<0)})
            gross=np.abs(c[:,w,:4,j]).sum(1);net=c[:,w,4,j]
            ratio=np.clip(1-np.abs(net)/np.maximum(gross,EPS),0,1)
            ratio[gross<=EPS]=np.nan
            pointgross=np.abs(common[w,:4,j]).sum()
            pointnet=common[w,4,j]
            rlo,rhi=np.nanquantile(ratio,[.025,.975])
            nlo,nhi=np.quantile(net,[.025,.975])
            # Descriptive nonlinear index; percentile ranges are not formal
            # hypothesis tests for absence of cancellation.
            cancel.append({**bbase,"Predictor_Window":window,"Index":index,
                           "Annual_net_mm":pointnet,"Annual_net_CI_lo_mm":nlo,"Annual_net_CI_hi_mm":nhi,
                           "Cancellation_fraction":1-abs(pointnet)/pointgross if pointgross>EPS else np.nan,
                           "Cancellation_percentile_lo":rlo,"Cancellation_percentile_hi":rhi})
    return contrasts,coef,cancel,valid_count

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",help="Optional project root")
    ap.add_argument("--replicates",type=int,default=5000)
    ap.add_argument("--seed",type=int,default=20261229)
    args=ap.parse_args()
    if args.replicates<1000:raise ValueError("Use at least 1000 replicates.")
    m,script06=module06()
    root=m.root_for(args.root)
    print("\n=== PAKET 4 | SIGNAL MECHANISM ===",flush=True)
    print(f"Project: {root}",flush=True)
    d,aligned,raw,receipt=m.load(root)
    log06,ref=verify(m,root,aligned,raw,receipt)
    print("[PASS] P01 and P04 step 06 manifests verified.",flush=True)
    omnibus=[];pairs=[];slopes=[];budget=[];fitrows=[];bc=[];bs=[];bcan=[];counts=[]
    for ii,basis in enumerate(m.BASES):
        for jj,w in enumerate(m.WEIGHTS):
            g=d[(d.Basis==basis)&(d.Weighting==w)].sort_values("Year")
            base=dict(Basis=basis,Weighting=w,N=len(g),First_Year=int(g.Year.min()),Last_Year=int(g.Year.max()))
            y,x=raw_arrays(g)
            local,o,p=contrast_tests(y,x,base,m)
            r=ref[(ref.Basis==basis)&(ref.Weighting==w)&(ref.Method=="OLS")].pivot(index="Season",columns="Index",values="Beta")
            if not np.allclose(local,r.reindex(index=SEASONS,columns=INDICES).to_numpy(),rtol=1e-10,atol=1e-10):
                raise ValueError("Local standardized slopes differ from step 06.")
            common,sl,bu,fi=common_point(y,x,base)
            omnibus+=o;pairs+=p;slopes+=sl;budget+=bu;fitrows+=fi
            for L in (1,2,3,4):
                rng=np.random.default_rng(np.random.SeedSequence([args.seed,ii,jj,L]))
                a,b,c,n=boot(y,x,base,local,common,L,args.replicates,rng)
                bc+=a;bs+=b;bcan+=c;counts.append({**base,"Block_Length":L,"Requested":args.replicates,"Valid":n})
            print(f"[PASS] {basis:13} / {w:15} | paired blocks 1-4, slope closure",flush=True)
    o=pd.DataFrame(omnibus);p=pd.DataFrame(pairs)
    o["q_BH_5_CR1"]=np.nan
    mask=o.Index!="ALL"
    o.loc[mask,"q_BH_5_CR1"]=o[mask].groupby(["Basis","Weighting"])["p_CR1"].transform(m.bh)
    p["q_BH_30_CR1"]=p.groupby(["Basis","Weighting"])["p_CR1"].transform(m.bh)
    budget=pd.DataFrame(budget);bc=pd.DataFrame(bc);bcan=pd.DataFrame(bcan)
    assert len(o)==36 and len(p)==180 and len(budget)==60 and len(bc)==720
    def primary(f):return f[(f.Basis=="Calendar")&(f.Weighting=="equal_dasarian")]
    print("\n--- Primary: year-clustered slope heterogeneity (approximate CR1) ---")
    print(primary(o)[["Index","F_CR1","p_CR1","q_BH_5_CR1"]].to_string(index=False,float_format=lambda v:f"{v:.5f}"))
    print("\n--- Primary: all Niño-3.4 pair contrasts, block 3 ---")
    pp=primary(bc);print(pp[(pp.Index=="NINO_3.4")&(pp.Block_Length==3)][["Season_A","Season_B","Difference_A_minus_B","CI_lo","CI_hi"]].to_string(index=False,float_format=lambda v:f"{v:.4f}"))
    print("\n--- Primary: common annual predictor window (mm / index SD) ---")
    print(primary(budget)[lambda a:a.Predictor_Window=="Annual"][["Index",*[s+"_mm_per_SD" for s in SEASONS],"Annual_net_mm","Cancellation_fraction"]].to_string(index=False,float_format=lambda v:f"{v:.3f}"))
    print("\n--- Primary: common D1 predictor window (mm / index SD) ---")
    print(primary(budget)[lambda a:a.Predictor_Window=="D1"][["Index",*[s+"_mm_per_SD" for s in SEASONS],"Annual_net_mm","Cancellation_fraction"]].to_string(index=False,float_format=lambda v:f"{v:.3f}"))
    output=root/"OUTPUT"/"TABLES"/"P04";logs=root/"OUTPUT"/"LOGS"/"P04"
    output.mkdir(parents=True,exist_ok=True);logs.mkdir(parents=True,exist_ok=True)
    frames={"P04_07_heterogeneity_CR1.csv":o,"P04_07_pairwise_CR1.csv":p,
            "P04_07_pairwise_block_bootstrap.csv":bc,"P04_07_common_window_coefficients.csv":pd.DataFrame(slopes),
            "P04_07_cancellation_budget.csv":budget,"P04_07_common_window_variance.csv":pd.DataFrame(fitrows),
            "P04_07_common_window_bootstrap.csv":pd.DataFrame(bs),
            "P04_07_cancellation_bootstrap.csv":bcan,"P04_07_bootstrap_QC.csv":pd.DataFrame(counts)}
    meta={}
    for name,f in frames.items():
        path=output/name;f.to_csv(path,index=False,encoding="utf-8-sig",float_format="%.12g")
        meta[name]={"rows":len(f),"sha256":m.sha(path)}
    log={"status":"PASS","timestamp_utc":datetime.now(timezone.utc).isoformat(),
         "input_sha256":{"aligned":m.sha(aligned),"raw":m.sha(raw),"p01_manifest":m.sha(receipt),
                         "step06_log":m.sha(log06),"step06_script":m.sha(script06)},
         "outputs":meta,"replicates":args.replicates,"blocks":[1,2,3,4],"seed":args.seed,
         "primary":"Calendar/equal_dasarian, N=34; block 3 display",
         "heterogeneity":"Fully interacted local-window sample-standardized OLS, separate seasons. CR1 covariance with year clusters, approximate F G-1 denominator; BH over 5 omnibus index and 30 pair tests separately per configuration; overall test unadjusted.",
         "bootstrap":"Paired circular blocks of year labels, restandardize and refit each resample; all models use identical draws. Percentile CIs nominal, not multiplicity adjusted; validity >=99%. No post-hoc selection of extreme contrasts.",
         "common_window":"Annual or D1 predictors identical for 4 seasonal rainfall totals and annual total; same 5 indices standardized across year labels, rainfall in mm. Exact slope and annual fitted/variance closure. Cancellation fraction=1-|net|/sum(abs(season slopes)); descriptive 0-1.",
         "limitations":["Local standardized slope contrasts test different windows and target SDs, not additive physical effects.",
                        "CR1 assumes independent year clusters; bootstrap sensitivity accounts for short serial dependence with limited sample.",
                        "Cancellation fraction is a descriptive nonlinear index, not proof of causal cancellation or a test of dilution.",
                        "Common-window coefficients are conditional associations; predictor time windows change the estimand.",
                        "In-sample, contemporaneous OLS; no forecast or causal claim. No interaction term in this matched team-specification analysis; step 08 handles model sensitivity."]}
    (logs/"P04_07_signal_summary.json").write_text(json.dumps(log,indent=2),encoding="utf-8")
    print("\nP04 STEP 07 COMPUTATION PASSED")
    print("Tables: OUTPUT/TABLES/P04")
    print("Log:    OUTPUT/LOGS/P04/P04_07_signal_summary.json")
    print("No raw/processed data, P05 or step 06 tables were modified.")

if __name__=="__main__":
    try:main()
    except Exception as exc:
        print(f"ERROR: {exc}",file=sys.stderr)
        raise SystemExit(1)
