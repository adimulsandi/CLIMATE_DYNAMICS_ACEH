from pathlib import Path
import os,pandas as pd,numpy as np
os.chdir(Path(__file__).resolve().parents[2])
T=Path('OUTPUT/TABLES/P06')
cols=['NINO_3.4','DMI','AUSMI','IMI','WNPMI']
def prepare(shift=0):
 d=pd.read_csv('DATA/PROCESSED/Aceh_Dasarian_Audited.csv')
 d.index=pd.PeriodIndex(d.TanggalDasarian,freq='M')
 assert (d.groupby(level=0).size()==3).all()
 a=[]
 for s,m,n in [('R1',-2,4),('R2',3,2),('D1',5,5),('D2',2,1)]:
  for y in range(1992,2025):
   t=pd.Period(str(y)+'-01',freq='M')+m-1+shift
   z=t+n-1
   obs=d.loc[t:z]
   assert len(obs)==3*n and z.year==y
   for l in range(4):
    b,e=(t-l,t-1) if l else (t,z)
    x=d.loc[b:e]
    assert len(x)==3*(l or n) and (not l or x.index.max()<t)
    a.append([s,y,l,str(t),str(z),str(b),str(e),obs.CH.sum(),*x[cols].mean()])
 return pd.DataFrame(a,columns=['season','year','window','start','end','first','last','obs',*cols])
