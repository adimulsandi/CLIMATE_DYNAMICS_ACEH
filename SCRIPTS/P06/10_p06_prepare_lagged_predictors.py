from design import *
a=prepare()
assert len(a)==528 and a.groupby(['season','year']).obs.nunique().max()==1
a.to_csv(T/'alignment.csv',index=False)
print(a[a.year==2024].iloc[:,:7].to_string(index=False))
