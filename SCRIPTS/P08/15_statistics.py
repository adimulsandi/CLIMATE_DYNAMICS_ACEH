import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'P06'))
from report import *
from scipy.stats import rankdata,theilslopes,kendalltau
import argparse
p=argparse.ArgumentParser(description="Rank statistics and STL decomposition")
p.add_argument("--skip-stl", action="store_true", help="Calculate all rainfall tables without Fig1 or STL.csv.")
args=p.parse_args()
d=pd.read_csv('DATA/PROCESSED/Aceh_Dasarian_Audited.csv')
t=T.parent/'P08'
x=d.groupby('Tahun').CH.sum()
rng=np.random.default_rng(20261229)
a=[]
for last in [2024,2020]:
 y=x.loc[:last].values;n=len(y);i,j=np.triu_indices(n,1)
 def test(v):
  u=(2*rankdata(v,axis=1).cumsum(1)-np.arange(1,n+1)*(n+1))[:,:-1]
  return np.sign(v[:,j]-v[:,i]).sum(1),abs(u).max(1),abs(u).argmax(1)
 s,k,h=[r[0] for r in test(y[None,:])]
 tau,p=kendalltau(range(n),y,method='asymptotic')
 assert np.isclose(s/len(j),tau)
 slope,_,lo,hi=theilslopes(y)
 row=[last,n,y.mean(),y.std(ddof=1),s,tau,p,slope,lo,hi,k,1991+h,min(1,2*np.exp(-6*k*k/(n**3+n**2))),np.corrcoef(y[1:],y[:-1])[0,1]]
 for L in [2,3,4]:
  ix=(rng.integers(n,size=(5000,n//L+1,1))+np.arange(L))%n
  ss,kk,_=test(y[ix.reshape(5000,-1)[:,:n]])
  row.extend([(1+(abs(ss)>=abs(s)).sum())/5001,(1+(kk>=k).sum())/5001])
 a.append(row)
z=pd.DataFrame(a,columns='end n mean sd S tau pMK Sen lower upper K split pPet r1 MK2 Pet2 MK3 Pet3 MK4 Pet4'.split())
z.to_csv(t/'annual_tests.csv',index=False);print(z.round(4).T)
desc=pd.DataFrame({'dasarian':d.CH.describe(),'monthly':d.groupby(['Tahun','Bulan']).CH.sum().describe(),'annual':x.describe()}).round(3)
desc.to_csv(t/'summary.csv')

if not args.skip_stl:
    from statsmodels.tsa.seasonal import STL
    fit=STL(d.CH.values,period=36,seasonal=13,trend=61,low_pass=37,robust=True)
    print(fit.config)
    r=fit.fit(inner_iter=2,outer_iter=15)
    assert np.allclose(d.CH,r.seasonal+r.trend+r.resid)
    v=pd.DataFrame(dict(date=d.TanggalDasarian,observed=d.CH,trend=r.trend,seasonal=r.seasonal,remainder=r.resid))
    v.to_csv(t/'STL.csv',index=False)
    fig,axs=plt.subplots(4,1,sharex=True,figsize=(6.6,5.5),layout='constrained')
    for ax,k,c in zip(axs,v.columns[1:],'abcd'):
     ax.plot(1991+np.arange(len(v))/36,v[k],lw=.75,color='#006795')
     ax.set_title(f'({c}) {k.capitalize()}',loc='left',fontsize=10);ax.set_xlim(1991,2025)
    axs[-1].set_xticks([1991,1996,2001,2006,2011,2016,2021,2024])
    fig.supylabel('Rainfall (mm per dasarian)',fontsize=10)
    plot(fig,Path('OUTPUT/FIGURES/P08/Fig1'))
