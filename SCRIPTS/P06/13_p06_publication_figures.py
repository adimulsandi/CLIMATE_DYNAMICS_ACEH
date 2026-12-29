from report import *
a=pd.read_csv(T/'intervals.csv').query("block==3 and ref=='clim'")
fig,axs=plt.subplots(2,2,figsize=(6.6,4.6),layout='constrained',sharex=True)
for ax,s,c in zip(axs.flat,['R1','R2','D1','D2'],'abcd'):
 g=a[a.season==s];ax.axvline(0,color='.55',ls=':')
 for i,r in enumerate(g.itertuples()):
  color='#006795' if i else '#b44c00'
  ax.hlines(i,r.low,r.high,color=color,lw=2);ax.scatter(r.gain,i,color=color)
 ax.set_yticks(range(4),['Same','1 mo','2 mo','3 mo']);ax.set_ylim(3.5,-.5);ax.set_title(f'({c}) {s}',loc='left')
fig.supxlabel('Climatology RMSE minus ridge RMSE (mm)',fontsize=10)
f=Path('OUTPUT/FIGURES/P06/Fig2');plot(fig,f)
b=pd.read_csv('OUTPUT/TABLES/P04/P04_08_OOS_paired_bootstrap.csv').query("Basis=='Calendar' and Weighting=='equal_dasarian' and Experiment=='E3' and Evaluation_Window=='Available' and Block_Length==3")
assert len(b)==8
fig,ax=plt.subplots(figsize=(6.5,3.4),layout='constrained')
y=np.arange(len(b));ax.axvline(0,color='.5',ls=':');ax.hlines(y,b.CI_lo_mm,b.CI_hi_mm,color='#006795');ax.scatter(b.RMSE_reduction_mm,y,color='#006795');ax.set_yticks(y,b.Reference+' to '+b.Alternative);ax.invert_yaxis();ax.set_xlabel('D1 RMSE reduction (mm)')
plot(fig,Path('OUTPUT/FIGURES/P04/F04_corrected'))
print("Fig2 and supplementary specification contrasts generated.")
