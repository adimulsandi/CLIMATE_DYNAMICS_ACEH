"""Reproduce the manuscript and supplement's CSV exhibit formatting.
All values are derived from intermediate tables; no reference values are read."""
from pathlib import Path
import pandas as pd
import shutil
import argparse

root = Path(__file__).resolve().parents[2]
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--skip-stl", action="store_true", help="Do not copy Fig1; its fit was skipped.")
args = p.parse_args()
t = root / "OUTPUT/TABLES"
T = t / "P06"
out = root / "OUTPUT/PUBLICATION"
(out / "Tables").mkdir(parents=True, exist_ok=True)
(out / "Figures").mkdir(parents=True, exist_ok=True)

def tab(name, x):
    x.to_csv(out / "Tables" / f"{name}.csv", index=False)
    print(f"{name}: {len(x)} rows")

def primary(f):
    return pd.read_csv(t / f).query("Basis=='Calendar' and Weighting=='equal_dasarian'")

tab("Table01", pd.read_csv(t/'P08/summary.csv',index_col=0).T[['count','mean','std','min','max']].rename(columns={'count':'n','std':'SD'}).reset_index(names='Unit').round(2))
z=pd.read_csv(t/'P08/annual_tests.csv')
tab("Table02",z[['end','tau','pMK','Sen','K','split','pPet']].rename(columns={'pMK':'MK','pPet':'Pettitt'}).round(3))
tab("Table03",pd.read_csv(t/'P03/verified.csv').round(2))
tab("Table04",pd.read_csv(t/'P03/boundaries.csv').replace({'OctSep_End':'Oct–Sep','FebJan_Start':'Feb–Jan'}).round(2))
r=primary('P04/P04_06_pearson.csv')
b=primary('P04/P04_06_coefficients.csv').query("Method=='HAC2' and Season!='Annual'").merge(r[['Season','Index','Pearson_r']],on=['Season','Index'])
b=b[['Season','Index','Pearson_r','Beta','SE','CI_low','CI_high','p','q_BH_25']].replace({'NINO_3.4':'Niño-3.4'}).round(4)
b.columns=['Season','Index','r','β','SE','Lower','Upper','p','q']
tab("Table05",b)
b=primary('P04/P04_07_cancellation_budget.csv').query("Predictor_Window=='Annual'").iloc[:,6:11].copy()
b.columns=['Index','R1','R2','D1','D2'];b=b.replace({'NINO_3.4':'Niño-3.4'})
b['Net']=b.iloc[:,1:5].sum(axis=1);b['C (%)']=100*(1-abs(b.Net)/b.iloc[:,1:5].abs().sum(axis=1))
tab("Table06",b.round(2))
m=primary('P05/P05_performance.csv').query("Evaluation_Window=='Available' and Experiment in ['E1','E2','E3','E4']")
m=m[(m.Model=='Ridge')|m.Experiment.isin(['E1','E3'])][['Experiment','Target','Model','RMSE_mm','MAE_mm','R2_OOS','RMSE_Skill']]
m.columns=['Design','Target','Method','RMSE','MAE','R²','Skill']
tab("Table07",m.round(3))
u=primary('P05/ADDITIONAL/P05_paired_block_bootstrap.csv').query("Block_Length==3 and Baseline=='Climatology' and Model in ['E1','E2','E3','E4']").iloc[:,[2,4,10,11,12]]
u.columns=['Target','Design','Reduction','Lower','Upper']
tab("Table08",u.round(2))
q=primary('P05/P05_annual_MSE_budget.csv')
w=q.pivot(index='Model',columns='Season',values='Own_MSE_mm2')[['R1','R2','D1','D2']]
w['Cross']=q.groupby('Model').Net_cross_term_mm2.sum();w['Total']=w.sum(axis=1)
tab("Table09",w.round().astype(int).reset_index())
v=pd.read_csv(T/'metrics.csv').query("model=='ridge'")[['season','window','RMSE','MAE','R2','skill','skillP']]
v.columns=['Season','Months','RMSE','MAE','R²','Skill','Skill P']
tab("Table10",v.round(3))
w=pd.read_csv(t/'P07/Table11.csv')
w.columns=['Season','Months','Design','Climate','Persist','Ridge','Skill']
tab("Table11",w)
a=pd.read_csv(T/'intervals.csv').query('block==3')
x=a[a.ref=='clim'][['season','window','gain','low','high']].copy()
for ref in ['persist','same']:
    g=a[a.ref==ref]
    assert (x[['season','window']].values==g[['season','window']].values).all()
    x[ref]=g.gain.values
x.columns=['Season','Window','Gain','Lower','Upper','Persist','Same']
tab("TableS1",x.round(2))
a=pd.read_csv(t/'P07/robustness.csv').query("mode=='forward' and model=='ridge'").pivot(index=['season','window'],columns='spec',values='skill').reset_index()
tab("TableS2",a.round(3))
z=pd.read_csv(t/'P08/annual_tests.csv').set_index('end')[['lower','upper','pMK','pPet','MK2','Pet2','MK3','Pet3','MK4','Pet4']].T.reset_index()
tab("TableS3",z.round(4))
figures=[('P08/Fig1','Fig1'),('P06/Fig2','Fig2'),('P04/F04_corrected','FigS1')]
for source,name in figures:
    if args.skip_stl and name=="Fig1": continue
    for ext in ("png","pdf"):
        inp=root/"OUTPUT/FIGURES"/(source+"."+ext)
        shutil.copyfile(inp,out/"Figures"/(name+"."+ext))
