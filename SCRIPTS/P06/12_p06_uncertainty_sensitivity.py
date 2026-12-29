from design import *
p=pd.read_csv(T/'predictions.csv')
r=np.random.default_rng(20261229);rows=[]
for L in range(1,5):
 idx=((r.integers(19,size=(5000,19//L+1,1))+np.arange(L))%19).reshape(5000,-1)[:,:19]
 for (s,l),g in p.groupby(['season','window']):
  for ref in ['clim','persist','same']:
   x=(p[(p.season==s)&(p.window==0)].ridge if ref=='same' else g[ref]).to_numpy()
   a=(x-g.obs.to_numpy())**2;b=(g.ridge.to_numpy()-g.obs.to_numpy())**2
   v=np.sqrt(a[idx].mean(1))-np.sqrt(b[idx].mean(1))
   rows.append([s,l,ref,L,a.mean()**.5-b.mean()**.5,*np.percentile(v,[2.5,97.5])])
d=pd.DataFrame(rows,columns='season window ref block gain low high'.split())
assert (d.low<=d.high).all() and len(d)==192
d.to_csv(T/'intervals.csv',index=False)
print(d.query("block==3 and ref=='clim'").round(2))
