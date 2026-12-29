import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'P06'))
from models import *
a=pd.read_csv(T/'alignment.csv').query('window in [0,3]')
b=prepare(1).query('window in [0,3]')
r=[pd.read_csv(T/'predictions.csv').query('window in [0,3]')]
for m in ['block','decade']:r.append(evaluate(a,m))
for spec in ['linear',*cols[2:]]:r.append(evaluate(a,spec=spec))
r.append(evaluate(b,spec='later'))
p=pd.concat(r)
for row in p.itertuples():
 tr=list(map(int,row.training.split()))
 assert row.year not in tr and (row.mode!='forward' or max(tr)<row.year)
 if row.mode!='forward':
  n=5 if row.mode=='block' else 10
  assert all((y-1991)//n!=(row.year-1991)//n for y in tr)
assert len(p)==1216 and p.groupby(['season','window','year','mode','spec']).size().max()==1
t=T.parent/'P07';p.to_csv(t/'validation.csv',index=False)
m=score(p);m.to_csv(t/'robustness.csv',index=False)
w=m.query("spec=='joint'").pivot(index=['season','window','mode'],columns='model',values='RMSE').reset_index().round(2)
w['skill']=(1-w.ridge/w.clim).round(3)
w.to_csv(t/'Table11.csv',index=False)
print(w.to_string(index=False))
