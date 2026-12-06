"""Secondary sensitivity check after training: paired seven-day calendar block bootstrap."""
from common import *
assert (O/'verification.json').exists();rng=np.random.default_rng(3003);B=2000;rows=[]
raw=pd.concat([pd.read_csv(f,parse_dates=['origin']) for f in sorted((O/'predictions').glob('*.csv.gz'))],ignore_index=True);raw=raw[raw.horizon.eq(24)].copy();t=raw.origin+pd.Timedelta(hours=24);raw['week']=(t.dt.day_of_year-1)//7;raw['nobs']=1
for dataset,g in raw.groupby('dataset'):
 years=sorted(g.year.unique());sites=sorted(g.station.unique());full=pd.MultiIndex.from_product([years,range(53),sites],names=['year','week','station']);nr=len(years)*53
 # Draw common weeks for all stations; retain each year's seasonal mixture in expectation.
 freq=np.hstack([rng.multinomial(53,np.full(53,1/53),(B,)) for yr in years]).astype(float)
 for scope,d in [('overall',g),('Q90',g[g.target>218])]:
  for k in MODELS:
   for comp in [k+'_zero','persistence']:
    h=d.assign(diff=(d[k+'_tuned']-d.target).abs()-(d[comp]-d.target).abs());agg=h.groupby(['year','week','station'])[['diff','nobs']].sum().reindex(full,fill_value=0);sm=agg['diff'].to_numpy().reshape(nr,-1);n=agg['nobs'].to_numpy().reshape(nr,-1);num=freq@sm;den=freq@n;assert (den>0).all();r=(num/den).mean(1);lo,hi=np.quantile(r,[.025,.975]);est=(sm.sum(0)/n.sum(0)).mean();rows.append(dict(dataset=dataset,scope=scope,model=k,compare=comp,change=est,low=lo,high=hi,replicates=B,block_days=7))
pd.DataFrame(rows).to_csv(O/'tables/secondary_week_block_24h.csv',index=False);print(pd.DataFrame(rows).round(2).to_string(index=False))
