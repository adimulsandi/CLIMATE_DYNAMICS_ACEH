from models import *
p=evaluate(pd.read_csv(T/'alignment.csv'))
assert len(p)==304 and not p.isna().any().any()
assert p.groupby(['season','year'])[['obs','clim','persist']].nunique().max().max()==1
p.to_csv(T/'predictions.csv',index=False)
m=score(p);m.to_csv(T/'metrics.csv',index=False)
print(m.query("model=='ridge'").round(3))
